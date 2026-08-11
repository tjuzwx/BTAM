import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from data.data_loader import SplitManifest
from data.mnist import _automatic_groups
from main import PAPER_SEEDS


def _labels(groups: list[list[int]], feature_count: int) -> np.ndarray:
    result = np.empty(feature_count, dtype=int)
    for group, indices in enumerate(groups):
        result[indices] = group
    return result


def _stability(reference: np.ndarray, current: np.ndarray) -> float:
    size = max(reference.max(), current.max()) + 1
    overlap = np.zeros((size, size), dtype=int)
    for left, right in zip(reference, current):
        overlap[left, right] += 1
    rows, columns = linear_sum_assignment(-overlap)
    mapping = dict(zip(columns, rows))
    aligned = np.asarray([mapping[value] for value in current])
    return float(np.mean(reference == aligned))


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 自动概念分组稳定性")
    parser.add_argument("--data", required=True, help="含 x 数组的 NPZ")
    parser.add_argument("--split", required=True)
    parser.add_argument("--concepts", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    x = np.load(args.data)["x"]
    manifest = SplitManifest.load(args.split)
    train = np.asarray(manifest.indices["lower_train"])
    standardized = (x - x[train].mean(0)) / x[train].std(0).clip(1e-6)
    reference = _labels(_automatic_groups(standardized[train], args.concepts, manifest.seed), x.shape[1])
    records = []
    for seed in PAPER_SEEDS:
        rng = np.random.default_rng(seed)
        subset = rng.choice(train, int(round(0.8 * len(train))), replace=False)
        labels = _labels(_automatic_groups(standardized[subset], args.concepts, seed), x.shape[1])
        records.append({"seed": seed, "ari": adjusted_rand_score(reference, labels), "sr": _stability(reference, labels)})
    Path(args.output).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
