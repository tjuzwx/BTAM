"""
Experiment: Concept Grouping Stability & Expert Prior Constraint
====================================================================
针对盲审意见 #3：
    BATM 当前采用 "基于统计相关 (Pearson/Spearman) 的自动聚类" 生成概念分组。
    在某些领域，特征间的统计相关性会随时间漂移，从而导致：
        (i)  不同时间窗口下分组结果不一致 → 概念语义不可对齐;
        (ii) 自动生成的"概念"不一定符合领域共识。

    本实验做两件事：
        1. 分组稳定性定量评估：
           - 将训练集按时间(或随机)切成 K 个滚动窗口;
           - 每个窗口独立做特征聚类;
           - 用 ARI / NMI 度量相邻窗口分组的一致性;
           - 输出"稳定性曲线"和"特征级跳变频率"。
        2. 专家先验约束分组：
           - 接受用户提供的 must-link / cannot-link 约束（来自领域知识）;
           - 实现"约束 K-Means / 约束谱聚类"，将统计聚类与专家先验融合;
           - 对比无约束 vs. 有约束的稳定性。

注: 本脚本为研究脚本，未含完整端到端训练；
    与 BATM 主流程的对接点是 `data/data_loader.py:get_real_dataset` 返回的
    `concept_groups`。可以把本脚本输出的 groups 写回 `concept_groups.csv`。
"""
import os
import sys
import json
import argparse
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ============================================================
#   1. 基础: 由 相关系数矩阵 得到 特征距离矩阵
# ============================================================
def feature_distance_matrix(X: np.ndarray, method: str = 'pearson') -> np.ndarray:
    """以 (1 - |corr|) 作为特征间距离。"""
    df = pd.DataFrame(X)
    if method == 'pearson':
        C = df.corr(method='pearson').values
    elif method == 'spearman':
        C = df.corr(method='spearman').values
    else:
        raise ValueError(method)
    C = np.nan_to_num(C, nan=0.0)
    D = 1.0 - np.abs(C)
    np.fill_diagonal(D, 0.0)
    # 保证对称且非负
    D = (D + D.T) / 2
    D = np.clip(D, 0, None)
    return D


def cluster_features(D: np.ndarray, n_concepts: int,
                     algo: str = 'hier') -> np.ndarray:
    """对特征做聚类，返回每个特征所在的概念簇 id (length=d)."""
    if algo == 'hier':
        # 层次聚类: 把 D 当 condensed distance
        Z = linkage(squareform(D, checks=False), method='average')
        labels = fcluster(Z, t=n_concepts, criterion='maxclust')
        return labels - 1
    elif algo == 'kmeans':
        return KMeans(n_clusters=n_concepts, n_init=10, random_state=0).fit_predict(D)
    elif algo == 'spectral':
        # 相似度矩阵: exp(-D)
        S = np.exp(-D / D.std())
        return SpectralClustering(
            n_clusters=n_concepts, affinity='precomputed',
            assign_labels='kmeans', random_state=0
        ).fit_predict(S)
    raise ValueError(algo)


# ============================================================
#   2. 时间窗口稳定性评估
# ============================================================
def rolling_windows(X: np.ndarray, n_windows: int = 5,
                    overlap: float = 0.5) -> List[np.ndarray]:
    """生成 n_windows 个滑动窗口的样本索引。"""
    N = X.shape[0]
    win_size = int(N / (n_windows * (1 - overlap) + overlap))
    win_size = max(win_size, 32)
    step = max(1, int(win_size * (1 - overlap)))
    windows = []
    for i in range(n_windows):
        s = i * step
        e = min(s + win_size, N)
        if e - s < 32:
            break
        windows.append(np.arange(s, e))
    return windows


def evaluate_stability(X: np.ndarray, n_concepts: int,
                       n_windows: int = 5,
                       algo: str = 'hier',
                       method: str = 'pearson') -> Dict:
    """返回相邻窗口分组之间的 ARI/NMI 序列以及每个特征跳变的频次。"""
    windows = rolling_windows(X, n_windows=n_windows)
    label_seq = []
    for idx in windows:
        D = feature_distance_matrix(X[idx], method=method)
        labels = cluster_features(D, n_concepts, algo=algo)
        label_seq.append(labels)

    ari, nmi = [], []
    for i in range(len(label_seq) - 1):
        ari.append(adjusted_rand_score(label_seq[i], label_seq[i + 1]))
        nmi.append(normalized_mutual_info_score(label_seq[i], label_seq[i + 1]))

    # 每个特征跨窗口的"跳变次数": 标签变化的次数
    label_mat = np.stack(label_seq, axis=0)  # (W, d)
    # 注意聚类标签是无序的: 这里只看"是否与上一个窗口相同的相对位置"做粗略近似。
    jump = (label_mat[1:] != label_mat[:-1]).sum(axis=0)

    return {
        'ari_per_step': ari,
        'nmi_per_step': nmi,
        'mean_ari': float(np.mean(ari)) if ari else float('nan'),
        'mean_nmi': float(np.mean(nmi)) if nmi else float('nan'),
        'feature_jump_freq': jump.tolist(),
        'label_sequence': label_mat.tolist(),
    }


# ============================================================
#   3. 专家先验约束聚类
# ============================================================
def apply_expert_priors(D: np.ndarray,
                        must_link: Optional[List[Tuple[int, int]]] = None,
                        cannot_link: Optional[List[Tuple[int, int]]] = None,
                        ml_weight: float = 0.0,
                        cl_weight: float = 1.0) -> np.ndarray:
    """把专家先验改写到距离矩阵 D 上。

    must-link  (i,j): 强制将 D[i,j] 调到极小 (~0);
    cannot-link(i,j): 强制将 D[i,j] 调到极大 (~1).
    """
    D = D.copy()
    if must_link:
        for i, j in must_link:
            D[i, j] = D[j, i] = ml_weight
    if cannot_link:
        for i, j in cannot_link:
            D[i, j] = D[j, i] = cl_weight
    return D


def constrained_clustering(X: np.ndarray, n_concepts: int,
                           must_link=None, cannot_link=None,
                           algo: str = 'hier',
                           method: str = 'pearson') -> np.ndarray:
    D = feature_distance_matrix(X, method=method)
    D = apply_expert_priors(D, must_link, cannot_link)
    return cluster_features(D, n_concepts, algo=algo)


def stability_with_priors(X: np.ndarray,
                          n_concepts: int,
                          must_link=None, cannot_link=None,
                          n_windows: int = 5,
                          algo: str = 'hier',
                          method: str = 'pearson') -> Dict:
    windows = rolling_windows(X, n_windows=n_windows)
    label_seq = []
    for idx in windows:
        labels = constrained_clustering(
            X[idx], n_concepts,
            must_link=must_link, cannot_link=cannot_link,
            algo=algo, method=method,
        )
        label_seq.append(labels)
    ari = [adjusted_rand_score(label_seq[i], label_seq[i + 1])
           for i in range(len(label_seq) - 1)]
    nmi = [normalized_mutual_info_score(label_seq[i], label_seq[i + 1])
           for i in range(len(label_seq) - 1)]
    return {
        'mean_ari': float(np.mean(ari)) if ari else float('nan'),
        'mean_nmi': float(np.mean(nmi)) if nmi else float('nan'),
        'ari_per_step': ari,
        'nmi_per_step': nmi,
        'label_sequence': [l.tolist() for l in label_seq],
    }


# ============================================================
#   4. 主入口: 对比 无约束 vs. 有专家先验
# ============================================================
def load_priors(path: Optional[str]) -> Dict:
    """专家先验 JSON 文件示例:
    {
      "must_link":   [["age", "tenure"], ["income", "credit_score"]],
      "cannot_link": [["age", "income"]]
    }
    """
    if path is None or not os.path.exists(path):
        return {'must_link': [], 'cannot_link': []}
    with open(path, 'r') as f:
        return json.load(f)


def _names_to_idx(pairs, feature_names):
    out = []
    for a, b in pairs:
        if a in feature_names and b in feature_names:
            out.append((feature_names.index(a), feature_names.index(b)))
    return out


def main(args):
    from data.data_loader import get_real_dataset
    train_ds, _, _, features, _, _ = get_real_dataset(args.data_name)
    X = train_ds.X.numpy() if hasattr(train_ds, 'X') else train_ds.tensors[0].numpy()

    priors = load_priors(args.priors)
    ml = _names_to_idx(priors.get('must_link', []), features)
    cl = _names_to_idx(priors.get('cannot_link', []), features)

    # 1) 无约束稳定性
    res_naive = evaluate_stability(
        X, n_concepts=args.n_concepts, n_windows=args.n_windows,
        algo=args.algo, method=args.corr,
    )
    # 2) 专家先验约束下的稳定性
    res_prior = stability_with_priors(
        X, n_concepts=args.n_concepts,
        must_link=ml, cannot_link=cl,
        n_windows=args.n_windows, algo=args.algo, method=args.corr,
    )

    os.makedirs(args.results, exist_ok=True)
    out_json = os.path.join(args.results, f'concept_stability_{args.data_name}.json')
    with open(out_json, 'w') as f:
        json.dump({
            'features': features,
            'n_concepts': args.n_concepts,
            'naive': res_naive,
            'with_prior': res_prior,
            'must_link_idx': ml,
            'cannot_link_idx': cl,
        }, f, indent=2, ensure_ascii=False)

    # 3) 可视化 ARI / NMI 对比柱状图
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = ['Naive', 'With Expert Prior']
    aris = [res_naive['mean_ari'], res_prior['mean_ari']]
    nmis = [res_naive['mean_nmi'], res_prior['mean_nmi']]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, aris, w, label='Mean ARI')
    ax.bar(x + w / 2, nmis, w, label='Mean NMI')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_title(f'Concept Grouping Stability [{args.data_name}]')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.results, f'concept_stability_{args.data_name}.png'),
                dpi=150)

    # 4) 特征级跳变频次条形图
    jump = np.array(res_naive['feature_jump_freq'])
    order = np.argsort(jump)[::-1]
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.bar(np.arange(len(features)), jump[order])
    ax2.set_xticks(np.arange(len(features)))
    ax2.set_xticklabels([features[i] for i in order], rotation=75, fontsize=7)
    ax2.set_ylabel('# label changes across windows')
    ax2.set_title(f'Feature-level Jump Frequency (naive) [{args.data_name}]')
    fig2.tight_layout()
    fig2.savefig(os.path.join(args.results, f'feature_jump_{args.data_name}.png'),
                 dpi=150)

    print(f'[naive] mean ARI={res_naive["mean_ari"]:.3f}, mean NMI={res_naive["mean_nmi"]:.3f}')
    print(f'[prior] mean ARI={res_prior["mean_ari"]:.3f}, mean NMI={res_prior["mean_nmi"]:.3f}')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_name', type=str, default='compas')
    p.add_argument('--n_concepts', type=int, default=4)
    p.add_argument('--n_windows', type=int, default=6)
    p.add_argument('--algo', choices=['hier', 'kmeans', 'spectral'], default='hier')
    p.add_argument('--corr', choices=['pearson', 'spearman'], default='pearson')
    p.add_argument('--priors', type=str, default=None,
                   help='JSON file of must_link / cannot_link constraints')
    p.add_argument('--results', type=str, default='./logs/results/concept_stability/')
    return p.parse_args()


if __name__ == '__main__':
    main(parse_args())
