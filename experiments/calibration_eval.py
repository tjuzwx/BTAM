"""
Experiment: Predictive Probability Calibration Evaluation
====================================================================
针对盲审意见 #4：
    高风险决策场景（医疗/金融）对预测概率的"可靠性"要求高，仅看 Macro-F1
    无法保证模型的概率输出可信。本脚本补充以下校准度指标与对比：

        - Expected Calibration Error (ECE)           [核心指标]
        - Maximum Calibration Error (MCE)
        - Brier Score (多分类一般化)
        - Negative Log-Likelihood (NLL)
        - Reliability Diagram (Calibration Plot)

    同时实现两类后处理校准方法，用于与 BATM 原生输出对比：
        - Temperature Scaling (Guo et al., 2017, ICML)
        - Vector Scaling

    输出:
        1) 在测试集上各方法的 ECE/MCE/Brier/NLL 表格 (CSV);
        2) 可靠性图 (Reliability Diagram) 对比图 (PNG);
        3) 置信度直方图 (Confidence Histogram).
"""
import os
import sys
import json
import argparse
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================
#                1.  校 准 度 指 标
# ============================================================
def expected_calibration_error(probs: np.ndarray, labels: np.ndarray,
                               n_bins: int = 15) -> Tuple[float, float, Dict]:
    """计算 ECE 与 MCE.

    Parameters
    ----------
    probs  : (N, C) softmax 概率
    labels : (N,)   ground-truth 标签 (int)
    n_bins : 等宽分箱数

    Returns
    -------
    ece    : Expected Calibration Error
    mce    : Maximum Calibration Error
    bin_info : 用于绘制可靠性图的中间统计
    """
    confidences = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_lowers = bin_edges[:-1]
    bin_uppers = bin_edges[1:]

    ece = 0.0
    mce = 0.0
    n = len(confidences)
    bin_acc, bin_conf, bin_count = [], [], []

    for lo, hi in zip(bin_lowers, bin_uppers):
        # 注意最后一个 bin 含右端点
        in_bin = (confidences > lo) & (confidences <= hi) if hi < 1.0 \
            else (confidences > lo) & (confidences <= hi + 1e-12)
        prop_in_bin = in_bin.sum() / max(n, 1)
        if in_bin.sum() > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            gap = abs(conf_in_bin - acc_in_bin)
            ece += prop_in_bin * gap
            mce = max(mce, gap)
            bin_acc.append(acc_in_bin)
            bin_conf.append(conf_in_bin)
            bin_count.append(int(in_bin.sum()))
        else:
            bin_acc.append(0.0)
            bin_conf.append((lo + hi) / 2)
            bin_count.append(0)

    return float(ece), float(mce), {
        'bin_lowers': bin_lowers.tolist(),
        'bin_uppers': bin_uppers.tolist(),
        'bin_acc': bin_acc,
        'bin_conf': bin_conf,
        'bin_count': bin_count,
    }


def multiclass_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """多分类 Brier Score: 平均 ||p - onehot||^2."""
    C = probs.shape[1]
    onehot = np.eye(C)[labels]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def nll(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-12) -> float:
    return float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + eps)))


# ============================================================
#         2.  后 处 理 校 准：Temperature / Vector Scaling
# ============================================================
class TemperatureScaler(nn.Module):
    """单参数温度缩放: p = softmax(logits / T)."""

    def __init__(self):
        super().__init__()
        self.T = nn.Parameter(torch.ones(1) * 1.5)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.T.clamp(min=1e-3)

    def fit(self, logits: torch.Tensor, labels: torch.Tensor,
            max_iter: int = 200, lr: float = 0.01):
        opt = torch.optim.LBFGS([self.T], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss
        opt.step(closure)
        return self


class VectorScaler(nn.Module):
    """每类一个温度: p = softmax(W ⊙ logits + b), W,b 均按类共享."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.W = nn.Parameter(torch.ones(num_classes))
        self.b = nn.Parameter(torch.zeros(num_classes))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits * self.W + self.b

    def fit(self, logits, labels, max_iter=200, lr=0.01):
        opt = torch.optim.LBFGS([self.W, self.b], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss
        opt.step(closure)
        return self


# ============================================================
#                3.  可视化: 可靠性图 + 置信度直方图
# ============================================================
def plot_reliability_diagram(bin_info_dict: Dict[str, Dict],
                             save_path: str,
                             title: str = 'Reliability Diagram'):
    """对若干方法的 bin_info 一起画在一张图上。"""
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='Perfect calibration')
    for name, info in bin_info_dict.items():
        ax.plot(info['bin_conf'], info['bin_acc'], 'o-', label=name)
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Accuracy')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(title)
    ax.legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


def plot_confidence_histogram(probs_dict: Dict[str, np.ndarray],
                              save_path: str, n_bins: int = 20):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, probs in probs_dict.items():
        ax.hist(probs.max(axis=1), bins=n_bins, alpha=0.4,
                label=name, density=True)
    ax.set_xlabel('Predicted confidence')
    ax.set_ylabel('Density')
    ax.set_title('Confidence Histogram')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)


# ============================================================
#                4.  Logits 收集
# ============================================================
def collect_logits(model, loader, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """对任意 (logits, _ = model(x)) 形式的模型抽取 logits 与标签."""
    model.eval()
    logits_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            logits_all.append(logits.cpu())
            labels_all.append(y.long().cpu())
    return torch.cat(logits_all, 0), torch.cat(labels_all, 0)


# ============================================================
#                5.  评 估 流 程 (一个数据集 / 一个模型 ckpt)
# ============================================================
def calibrate_and_report(logits_val: torch.Tensor, labels_val: torch.Tensor,
                         logits_test: torch.Tensor, labels_test: torch.Tensor,
                         n_bins: int = 15,
                         save_dir: Optional[str] = None,
                         tag: str = 'BATM') -> pd.DataFrame:
    """对一个模型的 logits 跑: raw / TempScale / VectorScale 三种."""
    num_classes = logits_val.shape[1]
    results = []
    probs_collection: Dict[str, np.ndarray] = {}
    bin_collection: Dict[str, Dict] = {}

    # ---- (a) Raw ----
    p_raw = F.softmax(logits_test, dim=-1).numpy()
    y_test = labels_test.numpy()
    ece, mce, info = expected_calibration_error(p_raw, y_test, n_bins=n_bins)
    results.append({
        'method': f'{tag}-Raw',
        'ECE': ece, 'MCE': mce,
        'Brier': multiclass_brier(p_raw, y_test),
        'NLL': nll(p_raw, y_test),
    })
    probs_collection[f'{tag}-Raw'] = p_raw
    bin_collection[f'{tag}-Raw'] = info

    # ---- (b) Temperature Scaling ----
    ts = TemperatureScaler()
    ts.fit(logits_val, labels_val)
    p_ts = F.softmax(ts(logits_test), dim=-1).detach().numpy()
    ece, mce, info = expected_calibration_error(p_ts, y_test, n_bins=n_bins)
    results.append({
        'method': f'{tag}-TempScale',
        'ECE': ece, 'MCE': mce,
        'Brier': multiclass_brier(p_ts, y_test),
        'NLL': nll(p_ts, y_test),
        'T': float(ts.T.item()),
    })
    probs_collection[f'{tag}-TempScale'] = p_ts
    bin_collection[f'{tag}-TempScale'] = info

    # ---- (c) Vector Scaling ----
    vs = VectorScaler(num_classes=num_classes)
    vs.fit(logits_val, labels_val)
    p_vs = F.softmax(vs(logits_test), dim=-1).detach().numpy()
    ece, mce, info = expected_calibration_error(p_vs, y_test, n_bins=n_bins)
    results.append({
        'method': f'{tag}-VectorScale',
        'ECE': ece, 'MCE': mce,
        'Brier': multiclass_brier(p_vs, y_test),
        'NLL': nll(p_vs, y_test),
    })
    probs_collection[f'{tag}-VectorScale'] = p_vs
    bin_collection[f'{tag}-VectorScale'] = info

    df = pd.DataFrame(results)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        df.to_csv(os.path.join(save_dir, f'calibration_{tag}.csv'), index=False)
        plot_reliability_diagram(
            bin_collection,
            save_path=os.path.join(save_dir, f'reliability_{tag}.png'),
            title=f'Reliability Diagram - {tag}')
        plot_confidence_histogram(
            probs_collection,
            save_path=os.path.join(save_dir, f'confidence_hist_{tag}.png'))
    return df


# ============================================================
#                 6. 主入口: 加载已训练 BATM checkpoint
# ============================================================
def main(args):
    from models.batm_taylor_network import BATM_TaylorNetwork
    from data.data_loader import get_real_dataset, DATASET_CONFIG

    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    train_ds, val_ds, test_ds, features, _, _ = get_real_dataset(args.data_name)
    cfg = DATASET_CONFIG[args.data_name]
    if cfg['type'] == 'regression':
        raise ValueError('校准度评估只针对分类任务。')

    num_classes = cfg['num_classes']
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model_params = dict(
        num_inputs=len(features), num_outputs=num_classes,
        concept_groups=None, input_layer='linear',
        hidden_dims=[64, 64, 32], order=2, rank=8,
        initial='Taylor', concept_dropout=0.1,
        batchnorm=True, encode_concepts=False,
        output_penalty=1e-4,
    )
    model = BATM_TaylorNetwork(**model_params).to(device)
    if args.ckpt and os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    else:
        print(f'[warn] checkpoint {args.ckpt} not found, using random weights '
              f'(仅用于检查脚本逻辑).')

    logits_val, labels_val = collect_logits(model, val_loader, device)
    logits_test, labels_test = collect_logits(model, test_loader, device)

    df = calibrate_and_report(
        logits_val, labels_val, logits_test, labels_test,
        n_bins=args.n_bins, save_dir=args.results, tag=args.data_name,
    )
    print(df.to_string(index=False))

    # 把 raw ECE 作为论文修改稿核心指标输出
    raw_row = df[df['method'].str.endswith('-Raw')].iloc[0]
    summary = {
        'dataset': args.data_name,
        'raw_ECE': float(raw_row['ECE']),
        'raw_MCE': float(raw_row['MCE']),
        'raw_Brier': float(raw_row['Brier']),
        'raw_NLL': float(raw_row['NLL']),
    }
    with open(os.path.join(args.results, f'calibration_summary_{args.data_name}.json'),
              'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_name', type=str, default='compas')
    p.add_argument('--ckpt', type=str, default='', help='已训练 BATM 模型权重路径')
    p.add_argument('--batch_size', type=int, default=512)
    p.add_argument('--n_bins', type=int, default=15)
    p.add_argument('--results', type=str, default='./logs/results/calibration/')
    p.add_argument('--use_gpu', type=int, default=1)
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
