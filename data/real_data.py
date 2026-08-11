from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np

from data.data_loader import ArrayDataset, PreparedData, regression_outer_folds, regression_outer_split
from data.mnist import _automatic_groups


PAPER_SPECS = {
    "airbnb": {"samples": 275_598, "features": 126, "concepts": 6, "folds": 1},
    "cme": {"samples": 137, "features": 21, "concepts": 6, "folds": 5},
    "adni": {"samples": 795, "features": 326, "concepts": 16, "folds": 5},
}

HF_CANDIDATES = {
    "airbnb": "kraina/airbnb",
    "cme": None,
    "adni": "Yugendharan/ADNI",
}


class PaperDatasetUnavailableError(RuntimeError):
    pass


def _read_local_npz(path: Path) -> tuple[np.ndarray, np.ndarray, list[list[int]] | None]:
    payload = np.load(path, allow_pickle=True)
    if "x" not in payload or "y" not in payload:
        raise ValueError("本地 NPZ 必须包含 x 和 y")
    groups = None
    if "concept_groups" in payload:
        raw = payload["concept_groups"].tolist()
        groups = [[int(index) for index in group] for group in raw]
    x = np.asarray(payload["x"], dtype=np.float32)
    y = np.asarray(payload["y"], dtype=np.float32).reshape(-1)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("论文等价 NPZ 必须先完成训练折内预处理，不能包含 NaN 或无穷值")
    return x, y, groups


def _read_surrogate(dataset_id: str, target_column: str | None, cache_dir: str | None):
    if not target_column:
        raise ValueError("代理表格数据必须显式指定 target_column")
    from datasets import concatenate_datasets, load_dataset

    dataset_dict = load_dataset(dataset_id, cache_dir=cache_dir)
    dataset = concatenate_datasets(list(dataset_dict.values()))
    frame = dataset.to_pandas()
    if target_column not in frame:
        raise ValueError(f"代理数据中不存在目标列 {target_column}")
    numeric = frame.select_dtypes(include=["number"]).dropna(axis=1, how="all")
    y = numeric.pop(target_column).to_numpy(dtype=np.float32)
    x = numeric.fillna(numeric.median()).to_numpy(dtype=np.float32)
    return x, y


def _prepare_fold(
    x: np.ndarray,
    y: np.ndarray,
    manifest,
    concept_count: int,
    seed: int,
    groups: list[list[int]] | None,
    paper_equivalent: bool,
    source_note: str,
    pollution_rate: float,
) -> PreparedData:
    train = np.asarray(manifest.indices["lower_train"])
    mean = x[train].mean(0)
    std = x[train].std(0).clip(1e-6)
    transformed_x = (x - mean) / std
    target_mean = float(y[train].mean())
    target_std = float(y[train].std().clip(1e-6))
    transformed_y = (y - target_mean) / target_std
    rng = np.random.default_rng(seed + 100_003 * int((manifest.outer_fold or 0) + 1))
    pollution_count = int(round(len(train) * pollution_rate))
    polluted_indices = np.asarray([], dtype=int)
    pollution_values = np.asarray([], dtype=float)
    if pollution_count:
        polluted_indices = rng.choice(train, pollution_count, replace=False)
        pollution_values = rng.normal(3.0, 3.0, pollution_count)
        transformed_y[polluted_indices] += pollution_values
    resolved_groups = groups or _automatic_groups(transformed_x[train], concept_count, seed)
    datasets = {
        name: ArrayDataset(transformed_x[indices], transformed_y[indices], np.asarray(indices))
        for name, indices in manifest.indices.items()
    }
    return PreparedData(
        datasets=datasets,
        manifest=manifest,
        concept_groups=resolved_groups,
        task="regression",
        num_outputs=1,
        target_mean=target_mean,
        target_std=target_std,
        paper_equivalent=paper_equivalent,
        source_note=source_note,
        preprocessing={
            "feature_mean": mean.tolist(),
            "feature_std": std.tolist(),
            "target_mean": target_mean,
            "target_std": target_std,
            "concept_groups": resolved_groups,
        },
        manipulation={
            "pollution_rate": pollution_rate,
            "polluted_indices": polluted_indices.astype(int).tolist(),
            "pollution_values": pollution_values.tolist(),
        },
    )


def load_tabular_dataset(
    name: str,
    seed: int,
    local_path: str | None = None,
    dataset_id: str | None = None,
    target_column: str | None = None,
    cache_dir: str | None = None,
    allow_surrogate_data: bool = False,
    pollution_rate: float = 0.0,
) -> list[PreparedData]:
    name = name.lower()
    if name not in PAPER_SPECS:
        raise ValueError(f"不支持的数据集：{name}")
    spec = PAPER_SPECS[name]
    groups = None
    if local_path:
        x, y, groups = _read_local_npz(Path(local_path))
        if x.shape != (spec["samples"], spec["features"]):
            raise ValueError(
                f"{name} 论文数据应为 {spec['samples']}×{spec['features']}，实际为 {x.shape}"
            )
        if name == "airbnb" and groups is None:
            raise ValueError("Airbnb 论文数据必须在 NPZ 中提供人工 concept_groups")
        if name == "airbnb" and [len(group) for group in groups] != [100, 7, 3, 7, 4, 5]:
            raise ValueError("Airbnb 人工概念组特征数必须依次为 100、7、3、7、4、5")
        paper_equivalent = True
        source_note = f"本地论文数据：{local_path}；sha256={hashlib.sha256(Path(local_path).read_bytes()).hexdigest()}"
    elif allow_surrogate_data and dataset_id:
        if name == "adni" and dataset_id == HF_CANDIDATES["adni"]:
            raise PaperDatasetUnavailableError("Yugendharan/ADNI 是原始影像压缩包，不是论文使用的 795×326 基线表")
        x, y = _read_surrogate(dataset_id, target_column, cache_dir)
        paper_equivalent = False
        source_note = f"非论文代理数据：Hugging Face {dataset_id}"
    else:
        candidate = HF_CANDIDATES[name] or "未找到可核验候选"
        raise PaperDatasetUnavailableError(
            f"未提供 {name} 的论文等价本地数据。Hugging Face 候选 {candidate} 与论文数据不等价；"
            "如仅做接口实验，须显式设置 allow_surrogate_data=true。"
        )

    manifests = (
        [regression_outer_split(len(x), seed, dataset=name)]
        if spec["folds"] == 1
        else regression_outer_folds(len(x), seed, folds=spec["folds"], dataset=name)
    )
    return [
        _prepare_fold(
            x,
            y,
            manifest,
            spec["concepts"],
            seed,
            groups,
            paper_equivalent,
            source_note,
            pollution_rate,
        )
        for manifest in manifests
    ]
