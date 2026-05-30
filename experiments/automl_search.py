"""
Experiment: AutoML Hyperparameter Search & Heuristic Initialization
====================================================================
针对盲审意见 #2：
    BATM 引入了 Taylor 阶数 (order)、Tucker 分解秩 (rank)、双层学习率比值
    (upper_lr / lower_lr) 等关键超参数，目前依赖手动网格搜索。
    本脚本提供两套互补的方案：

    (A) 基于 Optuna 的贝叶斯优化自动搜索 (TPE Sampler + Hyperband Pruner)
    (B) 基于输入特征维度 d 的启发式初值规则，给出 "开箱即用" 的推荐值，
        供首跑/资源受限场景使用。

启发式规则 (Heuristic) 设计动机:
    - Taylor 阶数 order:
        d <= 16   -> 3 阶  (低维任务可承担更高阶交互建模)
        16 < d<=64 -> 2 阶
        d > 64    -> 1~2 阶 (高维下三阶张量参数爆炸)
    - Tucker rank R:
        R = clip( ceil( sqrt(d) * c ), [4, 32] ),  c=1.5
        理论依据: Tucker 表达力随 R 增长亚线性饱和, R~O(sqrt(d)) 是经验拐点。
    - 学习率比值 ratio = upper_lr / lower_lr:
        ratio = 1.0 (噪声率<=10%) / 0.5 (10%<噪声率<=30%) / 0.2 (>30%)
        噪声越大, 上层 MetaWeightNet 越需要"慢学", 防止被坏验证梯度带偏。
"""
import os
import sys
import math
import json
import argparse
from dataclasses import dataclass, asdict
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, mean_squared_error

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.batm_taylor_network import BATM_TaylorNetwork
from optimizer.bilevel_optimizer import (
    MetaWeightNet,
    update_lower_level_meta,
    update_upper_level,
    update_lower_level_final,
)
from data.data_loader import get_real_dataset, DATASET_CONFIG

try:
    import optuna
    from optuna.samplers import TPESampler
    from optuna.pruners import HyperbandPruner
    _OPTUNA_OK = True
except ImportError:
    _OPTUNA_OK = False


# ============================================================
#                 (B)   启 发 式 初 值 规 则
# ============================================================
@dataclass
class BATMHyperParams:
    order: int
    rank: int
    lower_lr: float
    upper_lr: float
    penalty_coef: float
    hidden_dims: str  # 逗号分隔
    batch_size: int

    def to_dict(self) -> Dict:
        return asdict(self)


def heuristic_hparams(num_features: int,
                      num_samples: int,
                      noise_ratio: float = 0.0,
                      task_type: str = 'classification') -> BATMHyperParams:
    """根据输入维度/样本量/估计的噪声率给出推荐初值。

    Parameters
    ----------
    num_features : int
        输入特征维度 d.
    num_samples : int
        训练样本数 N. 用于设定 batch_size 与 penalty.
    noise_ratio : float
        粗估的训练集标签噪声比例 (若未知则填 0.0).
    task_type : {'classification','regression'}
    """
    d = num_features

    # ---- 1) Taylor 阶数 ----
    if d <= 16:
        order = 3
    elif d <= 64:
        order = 2
    else:
        order = 2  # 过高时 1 阶可能欠表达，2 阶 + 小 rank 通常是更稳的折中
        if d > 256:
            order = 1

    # ---- 2) Tucker rank ----
    rank = int(np.clip(math.ceil(math.sqrt(d) * 1.5), 4, 32))

    # ---- 3) 双层学习率比 ratio = upper / lower ----
    if noise_ratio <= 0.10:
        ratio = 1.0
    elif noise_ratio <= 0.30:
        ratio = 0.5
    else:
        ratio = 0.2

    lower_lr = 1e-2 if task_type == 'classification' else 5e-3
    upper_lr = lower_lr * ratio

    # ---- 4) Sparsity penalty: 样本越少越保守 ----
    penalty_coef = 1e-4 if num_samples < 5_000 else 1e-5

    # ---- 5) hidden_dims & batch_size ----
    if d <= 32:
        hidden = '64,64,32'
    elif d <= 128:
        hidden = '128,64,32'
    else:
        hidden = '256,128,64'
    bs = 256 if num_samples < 10_000 else 1024

    return BATMHyperParams(
        order=order, rank=rank,
        lower_lr=lower_lr, upper_lr=upper_lr,
        penalty_coef=penalty_coef,
        hidden_dims=hidden, batch_size=bs,
    )


# ============================================================
#         (A)   基于 Optuna 的贝叶斯自动搜索
# ============================================================
def _train_eval_once(hp: BATMHyperParams, data_pack, device,
                     max_epochs: int = 20,
                     pruner_hook=None) -> float:
    """简化训练循环 -> 返回验证集上的目标值 (待最大化: f1 / -rmse)。"""
    train_ds, val_ds, _, num_features, num_classes, is_reg = data_pack
    train_loader = DataLoader(train_ds, batch_size=hp.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=hp.batch_size, shuffle=True)

    model_params = dict(
        num_inputs=num_features, num_outputs=num_classes,
        concept_groups=None, input_layer='linear',
        hidden_dims=[int(x) for x in hp.hidden_dims.split(',')],
        order=hp.order, rank=hp.rank, initial='Taylor',
        concept_dropout=0.1, batchnorm=True,
        encode_concepts=False, output_penalty=1e-4,
    )
    lower = BATM_TaylorNetwork(**model_params).to(device)
    lower.init_kwargs = model_params
    upper = MetaWeightNet(input_size=1, hidden_size=100, output_size=1).to(device)
    opt_low = AdamW(lower.params(), lr=hp.lower_lr)
    opt_up = Adam(upper.params(), lr=hp.upper_lr)

    criterion = (nn.MSELoss(reduction='none') if is_reg
                 else nn.CrossEntropyLoss(reduction='none'))

    args_proxy = argparse.Namespace(
        lower_lr=hp.lower_lr, upper_lr=hp.upper_lr,
        penalty_coef=hp.penalty_coef,
    )

    best_score = -np.inf
    for ep in range(1, max_epochs + 1):
        lower.train(); upper.train()
        for tb, vb in zip(train_loader, val_loader):
            meta_model, _ = update_lower_level_meta(
                lower, upper, tb, criterion, args_proxy, device)
            update_upper_level(meta_model, opt_up, vb, criterion, device)
            update_lower_level_final(
                lower, upper, opt_low, tb, criterion, args_proxy, device)

        # 周期评估
        score = _eval(lower, val_loader, is_reg, device)
        best_score = max(best_score, score)
        if pruner_hook is not None:
            pruner_hook(ep, score)
    return float(best_score)


def _eval(lower, loader, is_reg, device):
    lower.eval()
    ys, yps = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y_hat, _ = lower(x)
            ys.append(y.cpu().numpy())
            yps.append(y_hat.cpu().numpy())
    y = np.concatenate(ys, axis=0)
    p = np.concatenate(yps, axis=0)
    if is_reg:
        rmse = float(np.sqrt(mean_squared_error(y, p)))
        return -rmse
    y_lab = p.argmax(-1) if p.ndim > 1 else (p > 0).astype(int)
    return float(f1_score(y, y_lab, average='macro'))


def make_objective(data_pack, device, max_epochs: int):
    def objective(trial: 'optuna.Trial'):
        hp = BATMHyperParams(
            order=trial.suggest_int('order', 1, 3),
            rank=trial.suggest_categorical('rank', [4, 8, 16, 24, 32]),
            lower_lr=trial.suggest_float('lower_lr', 1e-4, 5e-2, log=True),
            upper_lr=trial.suggest_float('upper_lr', 1e-5, 5e-2, log=True),
            penalty_coef=trial.suggest_float('penalty_coef', 1e-6, 1e-3, log=True),
            hidden_dims=trial.suggest_categorical(
                'hidden_dims', ['64,64,32', '128,64,32', '256,128,64']),
            batch_size=trial.suggest_categorical('batch_size', [256, 512, 1024]),
        )
        def hook(epoch, score):
            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return _train_eval_once(hp, data_pack, device, max_epochs, pruner_hook=hook)
    return objective


def run_optuna(args):
    if not _OPTUNA_OK:
        raise ImportError('请先 `pip install optuna` 再运行 AutoML 搜索。')

    device = torch.device('cuda' if torch.cuda.is_available() and args.use_gpu else 'cpu')
    train_ds, val_ds, test_ds, features, _, _ = get_real_dataset(args.data_name)
    cfg = DATASET_CONFIG[args.data_name]
    is_reg = cfg['type'] == 'regression'
    num_classes = cfg['num_classes']
    data_pack = (train_ds, val_ds, test_ds, len(features), num_classes, is_reg)

    study = optuna.create_study(
        direction='maximize',
        sampler=TPESampler(seed=args.seed, multivariate=True),
        pruner=HyperbandPruner(min_resource=3, max_resource=args.max_epochs,
                               reduction_factor=3),
        study_name=f'BATM-{args.data_name}',
    )
    study.optimize(
        make_objective(data_pack, device, args.max_epochs),
        n_trials=args.n_trials,
        show_progress_bar=True,
    )

    os.makedirs(args.results, exist_ok=True)
    with open(os.path.join(args.results, f'optuna_best_{args.data_name}.json'), 'w') as f:
        json.dump({
            'best_value': study.best_value,
            'best_params': study.best_params,
        }, f, indent=2, ensure_ascii=False)
    print('>>> Best params:', study.best_params)
    print('>>> Best value :', study.best_value)
    return study


def run_heuristic(args):
    """演示: 仅生成启发式初值, 打印 + 保存."""
    train_ds, _, _, features, _, _ = get_real_dataset(args.data_name)
    cfg = DATASET_CONFIG[args.data_name]
    hp = heuristic_hparams(
        num_features=len(features),
        num_samples=len(train_ds),
        noise_ratio=args.assumed_noise_ratio,
        task_type=cfg['type'],
    )
    os.makedirs(args.results, exist_ok=True)
    out = os.path.join(args.results, f'heuristic_{args.data_name}.json')
    with open(out, 'w') as f:
        json.dump(hp.to_dict(), f, indent=2, ensure_ascii=False)
    print(f'>>> Heuristic params for {args.data_name}:')
    for k, v in hp.to_dict().items():
        print(f'    {k} = {v}')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['heuristic', 'optuna'], default='heuristic')
    p.add_argument('--data_name', type=str, default='compas')
    p.add_argument('--results', type=str, default='./logs/results/automl/')
    p.add_argument('--use_gpu', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--n_trials', type=int, default=50)
    p.add_argument('--max_epochs', type=int, default=20)
    p.add_argument('--assumed_noise_ratio', type=float, default=0.0)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.mode == 'optuna':
        run_optuna(args)
    else:
        run_heuristic(args)
