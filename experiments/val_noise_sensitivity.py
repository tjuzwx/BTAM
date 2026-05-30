"""
Experiment: Validation Set Quality Degradation Sensitivity Analysis
====================================================================
补充实验 #1：
    双层优化假设存在干净的验证集，但实际场景中验证集本身也可能含噪。
    本实验系统性扫描验证集含噪率 eta_v ∈ {0, 5%, 10%, 15%, 20%, 30%, 40%, 50%}，
    分别在分类任务（标签翻转噪声）与回归任务（高斯噪声）下，
    评估 MetaWeightNet 学到的样本权重质量、模型 Macro-F1/RMSE 以及容错边界。

输出:
    1) 不同 eta_v 下的下游性能曲线（CSV + 图）。
    2) MetaWeightNet 输出的样本权重 与 "真噪声指示器" 的 AUC（衡量权重学习器准确性）。
    3) 容错边界（Fault-Tolerance Boundary）：性能相对纯净验证集下降不超过 5% 时
       允许的最大 eta_v。

"""
import os
import sys
import copy
import argparse
import json
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, f1_score, mean_squared_error
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.batm_taylor_network import BATM_TaylorNetwork
from optimizer.bilevel_optimizer import (
    MetaWeightNet,
    update_lower_level_meta,
    update_upper_level,
    update_lower_level_final,
)
from data.data_loader import get_real_dataset, DATASET_CONFIG


# ------------------------------------------------------------
#                   1. 验证集噪声注入
# ------------------------------------------------------------
def inject_label_noise_classification(
    dataset: torch.utils.data.Dataset,
    noise_ratio: float,
    num_classes: int,
    seed: int = 42,
) -> Tuple[torch.utils.data.Dataset, np.ndarray]:
    """对分类任务的验证集做对称标签翻转噪声。

    Returns
    -------
    noisy_dataset : Dataset
    is_noisy_mask : ndarray, shape (N,)
        1 表示该样本标签被翻转过（噪声样本），0 表示干净。
    """
    rng = np.random.RandomState(seed)
    new_ds = copy.deepcopy(dataset)
    N = len(new_ds)
    is_noisy = np.zeros(N, dtype=np.int64)

    n_corrupt = int(noise_ratio * N)
    if n_corrupt == 0:
        return new_ds, is_noisy

    idx = rng.choice(N, size=n_corrupt, replace=False)
    y = new_ds.y.clone() if hasattr(new_ds, 'y') else new_ds.tensors[1].clone()
    for i in idx:
        true_label = int(y[i].item())
        # 均匀地随机翻到其他类
        candidate = list(range(num_classes))
        candidate.remove(true_label)
        y[i] = rng.choice(candidate)
        is_noisy[i] = 1

    if hasattr(new_ds, 'y'):
        new_ds.y = y
    else:
        new_ds.tensors = (new_ds.tensors[0], y)
    return new_ds, is_noisy


def inject_label_noise_regression(
    dataset: torch.utils.data.Dataset,
    noise_ratio: float,
    noise_std_scale: float = 3.0,
    seed: int = 42,
) -> Tuple[torch.utils.data.Dataset, np.ndarray]:
    """对回归任务的验证集做加性高斯噪声（仅注入到一部分样本上）。"""
    rng = np.random.RandomState(seed)
    new_ds = copy.deepcopy(dataset)
    N = len(new_ds)
    is_noisy = np.zeros(N, dtype=np.int64)

    n_corrupt = int(noise_ratio * N)
    if n_corrupt == 0:
        return new_ds, is_noisy

    idx = rng.choice(N, size=n_corrupt, replace=False)
    y = new_ds.y.clone() if hasattr(new_ds, 'y') else new_ds.tensors[1].clone()
    sigma = float(y.std().item()) * noise_std_scale
    noise = torch.tensor(rng.normal(0, sigma, size=n_corrupt), dtype=y.dtype)
    y[idx] = y[idx] + noise
    is_noisy[idx] = 1

    if hasattr(new_ds, 'y'):
        new_ds.y = y
    else:
        new_ds.tensors = (new_ds.tensors[0], y)
    return new_ds, is_noisy


# ------------------------------------------------------------
#                2. 一次完整的 BATM 训练 (简化版)
# ------------------------------------------------------------
def train_batm_once(args, train_ds, val_ds, test_ds, num_features,
                    num_classes, device) -> Dict:
    """精简版 BATM 训练流程；与 main.py 中的三步循环对齐。"""
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model_params = dict(
        num_inputs=num_features,
        num_outputs=num_classes,
        concept_groups=None,
        input_layer='linear',
        hidden_dims=[64, 64, 32],
        order=args.order, rank=args.rank,
        initial='Taylor', concept_dropout=0.1,
        batchnorm=True, encode_concepts=False,
        output_penalty=1e-4,
    )
    lower = BATM_TaylorNetwork(**model_params).to(device)
    lower.init_kwargs = model_params
    upper = MetaWeightNet(input_size=1, hidden_size=100, output_size=1).to(device)

    opt_low = AdamW(lower.params(), lr=args.lower_lr)
    opt_up = Adam(upper.params(), lr=args.upper_lr)

    is_reg = (num_classes == 1)
    criterion = (nn.MSELoss(reduction='none') if is_reg
                 else nn.CrossEntropyLoss(reduction='none'))

    # 记录最后一个 epoch 上所有验证样本的 MetaWeightNet 权重，
    # 用于和"是否真噪声"标签计算 AUC。
    sample_weights_last_epoch = None

    for epoch in range(1, args.num_epochs + 1):
        lower.train(); upper.train()
        for tb, vb in zip(train_loader, val_loader):
            meta_model, _ = update_lower_level_meta(lower, upper, tb, criterion, args, device)
            update_upper_level(meta_model, opt_up, vb, criterion, device)
            update_lower_level_final(lower, upper, opt_low, tb, criterion, args, device)

        if epoch == args.num_epochs:
            # 推断每个验证样本被 MetaWeightNet 赋予的权重
            sample_weights_last_epoch = _infer_meta_weights(
                lower, upper, val_ds, criterion, device, args.batch_size
            )

    # ---- Test ----
    score = _eval_test(lower, test_loader, is_reg, device)
    return {'test_metric': score, 'val_weights': sample_weights_last_epoch}


def _infer_meta_weights(lower, upper, val_ds, criterion, device, bs):
    """对验证集每个样本计算 MetaWeightNet 输出权重。"""
    loader = DataLoader(val_ds, batch_size=bs, shuffle=False)
    lower.eval(); upper.eval()
    all_w = []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if isinstance(criterion, nn.CrossEntropyLoss):
                y = y.long()
            y_hat, _ = lower(x)
            cost = criterion(y_hat, y)
            if cost.dim() > 1:
                cost = cost.mean(dim=tuple(range(1, cost.dim())))
            w = upper(cost.view(-1, 1)).squeeze(-1)
            all_w.append(w.cpu().numpy())
    return np.concatenate(all_w, axis=0)


def _eval_test(lower, test_loader, is_reg, device):
    lower.eval()
    ys, yps = [], []
    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y_hat, _ = lower(x)
            ys.append(y.cpu().numpy())
            yps.append(y_hat.cpu().numpy())
    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(yps, axis=0)
    if is_reg:
        return float(np.sqrt(mean_squared_error(y_true, y_pred)))
    else:
        y_label = y_pred.argmax(axis=-1) if y_pred.ndim > 1 else (y_pred > 0).astype(int)
        return float(f1_score(y_true, y_label, average='macro'))


# ------------------------------------------------------------
#         3. 主入口：扫描验证集含噪率 + 容错边界
# ------------------------------------------------------------
def sweep_validation_noise(args):
    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    train_ds, val_ds_clean, test_ds, features, _, _ = get_real_dataset(args.data_name)
    cfg = DATASET_CONFIG[args.data_name]
    is_reg = cfg['type'] == 'regression'
    num_classes = cfg['num_classes']

    noise_levels = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
    rows = []
    for eta_v in noise_levels:
        # ---- 1) 注入验证集噪声 ----
        if is_reg:
            val_ds, is_noisy = inject_label_noise_regression(
                val_ds_clean, eta_v, seed=args.seed)
        else:
            val_ds, is_noisy = inject_label_noise_classification(
                val_ds_clean, eta_v, num_classes, seed=args.seed)

        # ---- 2) 训练 BATM ----
        out = train_batm_once(args, train_ds, val_ds, test_ds,
                              len(features), num_classes, device)
        test_metric = out['test_metric']
        val_w = out['val_weights']

        # ---- 3) MetaWeightNet 学习器准确性 ----
        # 期望：噪声样本的权重应显著小于干净样本 -> 用 (1 - weight) 作为"噪声分数"。
        if 0 < eta_v < 1 and val_w is not None and is_noisy.sum() > 0:
            noise_score = 1.0 - val_w
            try:
                weight_auc = roc_auc_score(is_noisy, noise_score)
            except Exception:
                weight_auc = float('nan')
        else:
            weight_auc = float('nan')

        rows.append(dict(
            eta_v=eta_v,
            test_metric=test_metric,
            metaweightnet_auc=weight_auc,
        ))
        print(f'[eta_v={eta_v:.2f}]  test={test_metric:.4f}  '
              f'weight_AUC={weight_auc if isinstance(weight_auc, float) else weight_auc:.4f}')

    df = pd.DataFrame(rows)

    # ---- 4) 容错边界：相对 eta_v=0 性能下降 < 5% 的最大 eta_v ----
    base = df.loc[df['eta_v'] == 0.0, 'test_metric'].iloc[0]
    if is_reg:
        # 回归: 越小越好；下降意味着 RMSE 升高
        df['rel_drop'] = (df['test_metric'] - base) / abs(base)
        tolerance = df[df['rel_drop'] <= 0.05]
    else:
        # 分类: F1 越大越好；下降意味着 F1 下跌
        df['rel_drop'] = (base - df['test_metric']) / abs(base)
        tolerance = df[df['rel_drop'] <= 0.05]
    boundary = tolerance['eta_v'].max() if len(tolerance) else 0.0
    print(f'\n>>> Fault-Tolerance Boundary  eta_v* = {boundary:.2f}')

    # ---- 5) 保存与可视化 ----
    os.makedirs(args.results, exist_ok=True)
    csv_path = os.path.join(args.results, f'val_noise_sensitivity_{args.data_name}.csv')
    df.to_csv(csv_path, index=False)

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(df['eta_v'], df['test_metric'], 'o-', label='Test metric', color='tab:blue')
    ax1.set_xlabel('Validation noise ratio  $\\eta_v$')
    ax1.set_ylabel('RMSE' if is_reg else 'Macro-F1', color='tab:blue')
    ax2 = ax1.twinx()
    ax2.plot(df['eta_v'], df['metaweightnet_auc'], 's--', label='MetaWeightNet AUC',
             color='tab:red')
    ax2.set_ylabel('MetaWeightNet AUC', color='tab:red')
    ax1.axvline(boundary, ls=':', color='gray', label=f'Boundary={boundary:.2f}')
    plt.title(f'Validation Quality Sensitivity [{args.data_name}]')
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, f'val_noise_sensitivity_{args.data_name}.png'),
                dpi=150)
    with open(os.path.join(args.results, f'val_noise_boundary_{args.data_name}.json'),
              'w') as f:
        json.dump({'boundary_eta_v': float(boundary), 'baseline': float(base)}, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_name', type=str, default='compas')
    p.add_argument('--results', type=str, default='./logs/results/val_noise/')
    p.add_argument('--use_gpu', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--num_epochs', type=int, default=30)
    p.add_argument('--order', type=int, default=2)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--lower_lr', type=float, default=1e-2)
    p.add_argument('--upper_lr', type=float, default=1e-2)
    p.add_argument('--penalty_coef', type=float, default=1e-5)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    sweep_validation_noise(args)