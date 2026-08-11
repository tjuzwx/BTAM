from __future__ import annotations

from pathlib import Path

import numpy as np

from data.data_loader import ArrayDataset, PreparedData, four_way_split


DATASET_ID = "ylecun/mnist"
NOISE_MAP_A = np.asarray([6, 7, 8, 5, 9, 3, 0, 1, 3, 4])
NOISE_MAP_B = np.asarray([8, 4, 3, 8, 7, 8, 8, 9, 9, 7])


def _automatic_groups(x_train: np.ndarray, group_count: int, seed: int) -> list[list[int]]:
    from sklearn.cluster import SpectralClustering

    correlation = np.nan_to_num(np.abs(np.corrcoef(x_train, rowvar=False)), nan=0.0)
    np.fill_diagonal(correlation, 1.0)
    labels = SpectralClustering(
        n_clusters=group_count,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,
    ).fit_predict(correlation)
    return [np.flatnonzero(labels == group).astype(int).tolist() for group in range(group_count)]


def _apply_class_dependent_noise(
    labels: np.ndarray, train_indices: np.ndarray, rate: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    noisy = labels.copy()
    changed = []
    for label in range(10):
        candidates = train_indices[labels[train_indices] == label]
        selected_count = int(round(len(candidates) * rate))
        selected = rng.choice(candidates, selected_count, replace=False)
        first_count = int(round(selected_count * 0.7))
        rng.shuffle(selected)
        changed.extend(selected.astype(int).tolist())
        noisy[selected[:first_count]] = NOISE_MAP_A[label]
        noisy[selected[first_count:]] = NOISE_MAP_B[label]
    return noisy, np.asarray(changed, dtype=int)


def load_mnist(
    seed: int,
    cache_dir: str | None = None,
    revision: str | None = None,
    pca_components: int = 128,
    label_noise: float = 0.2,
    imbalance_ratio: int = 1,
) -> PreparedData:
    from datasets import concatenate_datasets, load_dataset
    from sklearn.decomposition import PCA

    options = {"cache_dir": cache_dir} if cache_dir else {}
    if revision:
        options["revision"] = revision
    dataset_dict = load_dataset(DATASET_ID, **options)
    combined = concatenate_datasets([dataset_dict["train"], dataset_dict["test"]])
    labels = np.asarray(combined["label"], dtype=np.int64)
    images = np.stack(
        [np.asarray(image, dtype=np.float32).reshape(-1) / 255.0 for image in combined["image"]]
    )
    manifest = four_way_split(len(labels), seed, labels=labels, dataset="mnist")
    train_indices = np.asarray(manifest.indices["lower_train"])
    rng = np.random.default_rng(seed)

    selected_train = train_indices
    if imbalance_ratio > 1:
        majority_floor = min(np.sum(labels[train_indices] == label) for label in range(5, 10))
        keep_per_minority = max(1, majority_floor // imbalance_ratio)
        minority = [
            rng.choice(train_indices[labels[train_indices] == label], keep_per_minority, replace=False)
            for label in range(5)
        ]
        majority = [train_indices[labels[train_indices] == label] for label in range(5, 10)]
        selected_train = rng.permutation(np.concatenate(minority + majority))

    pca = PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)
    pca.fit(images[selected_train])
    features = pca.transform(images).astype(np.float32)
    noisy_labels, noisy_indices = _apply_class_dependent_noise(labels, selected_train, label_noise, rng)
    data_indices = dict(manifest.indices)
    data_indices["lower_train"] = selected_train.astype(int).tolist()
    datasets = {
        name: ArrayDataset(features[indices], noisy_labels[indices] if name == "lower_train" else labels[indices], indices)
        for name, values in data_indices.items()
        for indices in [np.asarray(values)]
    }
    groups = _automatic_groups(features[selected_train], 10, seed)
    return PreparedData(
        datasets=datasets,
        manifest=manifest,
        concept_groups=groups,
        task="classification",
        num_outputs=10,
        source_note=f"Hugging Face: {DATASET_ID}；PCA 仅在下层训练集拟合",
        preprocessing={
            "pca_components": pca.components_.tolist(),
            "pca_mean": pca.mean_.tolist(),
            "concept_groups": groups,
        },
        manipulation={
            "imbalance_ratio": imbalance_ratio,
            "selected_lower_train_indices": selected_train.astype(int).tolist(),
            "label_noise": label_noise,
            "noisy_indices": noisy_indices.astype(int).tolist(),
            "noise_map_a": NOISE_MAP_A.tolist(),
            "noise_map_b": NOISE_MAP_B.tolist(),
        },
    )
