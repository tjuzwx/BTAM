from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


SPLIT_NAMES = ("lower_train", "meta", "tune", "test")


@dataclass(frozen=True)
class SplitManifest:
    seed: int
    indices: dict[str, list[int]]
    stratified: bool
    dataset: str = ""
    outer_fold: int | None = None

    def validate(self, sample_count: int | None = None) -> None:
        if tuple(self.indices) != SPLIT_NAMES:
            raise ValueError(f"划分必须依次包含 {SPLIT_NAMES}")
        merged = [index for name in SPLIT_NAMES for index in self.indices[name]]
        if len(merged) != len(set(merged)):
            raise ValueError("数据划分存在索引重叠")
        if sample_count is not None and sorted(merged) != list(range(sample_count)):
            raise ValueError("数据划分没有完整覆盖样本")

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SplitManifest:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray, sample_ids: np.ndarray | None = None) -> None:
        self.x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        y_array = np.asarray(y)
        self.y = torch.as_tensor(y_array, dtype=torch.long if np.issubdtype(y_array.dtype, np.integer) else torch.float32)
        self.sample_ids = np.asarray(sample_ids if sample_ids is not None else np.arange(len(self.x)))

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


@dataclass
class PreparedData:
    datasets: dict[str, ArrayDataset]
    manifest: SplitManifest
    concept_groups: list[list[int]]
    task: str
    num_outputs: int
    target_mean: float | None = None
    target_std: float | None = None
    paper_equivalent: bool = True
    source_note: str = ""
    preprocessing: dict[str, Any] | None = None
    manipulation: dict[str, Any] | None = None


def _allocate_counts(size: int, ratios: tuple[float, ...]) -> list[int]:
    raw = np.asarray(ratios, dtype=float) / sum(ratios) * size
    counts = np.floor(raw).astype(int)
    for index in np.argsort(-(raw - counts), kind="stable")[: size - int(counts.sum())]:
        counts[index] += 1
    return counts.tolist()


def four_way_split(
    sample_count: int,
    seed: int,
    labels: np.ndarray | None = None,
    ratios: tuple[float, float, float, float] = (0.7, 0.1, 0.1, 0.1),
    dataset: str = "",
) -> SplitManifest:
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in SPLIT_NAMES]
    if labels is None:
        groups = [np.arange(sample_count)]
    else:
        labels = np.asarray(labels).reshape(-1)
        if len(labels) != sample_count:
            raise ValueError("标签数量与样本数量不一致")
        groups = [np.flatnonzero(labels == value) for value in np.unique(labels)]
    for group in groups:
        shuffled = rng.permutation(group)
        counts = _allocate_counts(len(group), ratios)
        start = 0
        for bucket, count in zip(buckets, counts):
            bucket.extend(int(index) for index in shuffled[start : start + count])
            start += count
    for bucket in buckets:
        rng.shuffle(bucket)
    manifest = SplitManifest(
        seed=int(seed),
        indices={name: values for name, values in zip(SPLIT_NAMES, buckets)},
        stratified=labels is not None,
        dataset=dataset,
    )
    manifest.validate(sample_count)
    return manifest


def regression_outer_split(sample_count: int, seed: int, dataset: str = "") -> SplitManifest:
    return four_way_split(sample_count, seed, ratios=(0.7, 0.1, 0.1, 0.1), dataset=dataset)


def regression_outer_folds(sample_count: int, seed: int, folds: int = 5, dataset: str = "") -> list[SplitManifest]:
    rng = np.random.default_rng(seed)
    fold_indices = np.array_split(rng.permutation(sample_count), folds)
    manifests: list[SplitManifest] = []
    for fold, test_indices in enumerate(fold_indices):
        remaining = np.setdiff1d(np.arange(sample_count), test_indices, assume_unique=True)
        remaining = rng.permutation(remaining)
        counts = _allocate_counts(len(remaining), (7, 1, 1))
        lower_end = counts[0]
        meta_end = lower_end + counts[1]
        manifest = SplitManifest(
            seed=int(seed),
            indices={
                "lower_train": remaining[:lower_end].astype(int).tolist(),
                "meta": remaining[lower_end:meta_end].astype(int).tolist(),
                "tune": remaining[meta_end:].astype(int).tolist(),
                "test": test_indices.astype(int).tolist(),
            },
            stratified=False,
            dataset=dataset,
            outer_fold=fold,
        )
        manifest.validate(sample_count)
        manifests.append(manifest)
    return manifests


def _normal_cdf(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    scaled = (x - mean) / (std * math.sqrt(2.0))
    return 0.5 * (1.0 + np.vectorize(math.erf)(scaled))


def _regression_signal(x: np.ndarray) -> np.ndarray:
    return (
        -2 * np.sin(2 * x[:, 0])
        + 8 * np.square(x[:, 1])
        + 7 * np.sin(x[:, 2]) / (2 - np.sin(x[:, 2]))
        + 6 * np.exp(-x[:, 3])
        + x[:, 4] ** 3
        + 1.5 * (x[:, 4] - 1) ** 2
        + 5 * x[:, 5]
        + 10 * np.sin(np.exp(-x[:, 6] / 2))
        - 10 * _normal_cdf(x[:, 7], 0.5, 0.8)
    )


def _base_regression_noise(size: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "A":
        choose_tail = rng.random(size) >= 0.8
        return rng.normal(np.where(choose_tail, 8.0, -2.0), 1.0)
    if kind == "B":
        choose_tail = rng.random(size) >= 0.8
        return rng.normal(np.where(choose_tail, 20.0, 0.0), 1.0)
    if kind == "C":
        return rng.standard_t(2, size)
    raise ValueError("回归基础噪声仅支持 A、B、C")


def _datasets_from_manifest(x: np.ndarray, y: np.ndarray, manifest: SplitManifest) -> dict[str, ArrayDataset]:
    return {
        name: ArrayDataset(x[indices], y[indices], np.asarray(indices))
        for name, indices in manifest.indices.items()
    }


def generate_synthetic_regression(
    seed: int,
    noise: str = "A",
    pollution_rate: float = 0.0,
    sample_count: int = 200,
    feature_count: int = 100,
) -> PreparedData:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, size=(sample_count, feature_count))
    y = _regression_signal(x)
    manifest = regression_outer_split(sample_count, seed, dataset="synthetic_regression")
    train_indices = np.asarray(manifest.indices["lower_train"])
    feature_mean = x[train_indices].mean(0)
    feature_std = x[train_indices].std(0).clip(1e-6)
    x = (x - feature_mean) / feature_std
    y_with_noise = y.copy()
    y_with_noise[train_indices] += _base_regression_noise(len(train_indices), noise, rng)
    target_mean = float(y_with_noise[train_indices].mean())
    target_std = float(y_with_noise[train_indices].std().clip(1e-6))
    y_scaled = (y_with_noise - target_mean) / target_std
    pollution_size = int(round(len(train_indices) * pollution_rate))
    polluted: np.ndarray = np.asarray([], dtype=int)
    pollution_values = np.asarray([], dtype=float)
    if pollution_size:
        polluted = rng.choice(train_indices, pollution_size, replace=False)
        pollution_values = rng.normal(3.0, 3.0, pollution_size)
        y_scaled[polluted] += pollution_values

    return PreparedData(
        datasets=_datasets_from_manifest(x.astype(np.float32), y_scaled.astype(np.float32), manifest),
        manifest=manifest,
        concept_groups=[[index] for index in range(feature_count)],
        task="regression",
        num_outputs=1,
        target_mean=target_mean,
        target_std=target_std,
        preprocessing={
            "feature_mean": feature_mean.tolist(),
            "feature_std": feature_std.tolist(),
            "target_mean": target_mean,
            "target_std": target_std,
        },
        manipulation={
            "base_noise": noise,
            "pollution_rate": pollution_rate,
            "polluted_indices": polluted.astype(int).tolist(),
            "pollution_values": pollution_values.tolist(),
        },
    )


def generate_synthetic_classification(
    seed: int,
    label_noise: float = 0.0,
    imbalance_ratio: int = 1,
    sample_count: int = 10_000,
    feature_count: int = 100,
) -> PreparedData:
    rng = np.random.default_rng(seed)
    w = rng.uniform(0, 1, size=(sample_count, feature_count))
    u = rng.uniform(0, 1, size=(sample_count, 1))
    x = (w + u) / 2
    score = (x[:, 0] - 0.5) ** 2 + (x[:, 1] - 0.5) ** 2 - 0.08
    y = (score > 0).astype(np.int64)
    manifest = four_way_split(sample_count, seed, labels=y, dataset="synthetic_classification")
    train_indices = np.asarray(manifest.indices["lower_train"])
    selected_train = train_indices

    if imbalance_ratio > 1:
        class_indices = {label: train_indices[y[train_indices] == label] for label in (0, 1)}
        minority = min(class_indices, key=lambda label: len(class_indices[label]))
        majority = 1 - minority
        keep_minority = max(1, len(class_indices[majority]) // imbalance_ratio)
        selected = rng.choice(class_indices[minority], min(keep_minority, len(class_indices[minority])), replace=False)
        selected_train = rng.permutation(np.concatenate([class_indices[majority], selected]))
    noisy_count = int(round(len(selected_train) * label_noise))
    noisy_indices = np.asarray([], dtype=int)
    if noisy_count:
        noisy_indices = rng.choice(selected_train, noisy_count, replace=False)
        y[noisy_indices] = 1 - y[noisy_indices]

    feature_mean = x[selected_train].mean(0)
    feature_std = x[selected_train].std(0).clip(1e-6)
    x = (x - feature_mean) / feature_std
    data_indices = dict(manifest.indices)
    data_indices["lower_train"] = selected_train.astype(int).tolist()
    return PreparedData(
        datasets={
            name: ArrayDataset(x[indices].astype(np.float32), y[indices], np.asarray(indices))
            for name, indices in data_indices.items()
        },
        manifest=manifest,
        concept_groups=[[index] for index in range(feature_count)],
        task="classification",
        num_outputs=2,
        preprocessing={"feature_mean": feature_mean.tolist(), "feature_std": feature_std.tolist()},
        manipulation={
            "imbalance_ratio": imbalance_ratio,
            "selected_lower_train_indices": selected_train.astype(int).tolist(),
            "label_noise": label_noise,
            "noisy_indices": noisy_indices.astype(int).tolist(),
        },
    )


DATASET_CONFIG: dict[str, dict[str, Any]] = {
    "synthetic_regression": {"type": "regression", "num_classes": 1},
    "synthetic_classification": {"type": "classification", "num_classes": 2},
    "airbnb": {"type": "regression", "num_classes": 1},
    "cme": {"type": "regression", "num_classes": 1},
    "adni": {"type": "regression", "num_classes": 1},
    "mnist": {"type": "classification", "num_classes": 10},
    "celebamask_hq": {"type": "classification", "num_classes": 2},
}
