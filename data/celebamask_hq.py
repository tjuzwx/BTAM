from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from data.data_loader import ArrayDataset, PreparedData, four_way_split
from data.mnist import _automatic_groups


DATASET_ID = "eurecom-ds/celeba-hq"
SMILING_INDEX = 31


def _smiling_value(record: dict) -> int:
    attributes = record.get("attributes", record.get("attr"))
    if isinstance(attributes, dict):
        value = attributes.get("Smiling", attributes.get("smiling"))
    elif attributes is not None:
        value = attributes[SMILING_INDEX]
    else:
        value = record.get("Smiling", record.get("smiling"))
    if value is None:
        raise ValueError("Hugging Face 数据记录中缺少 Smiling 属性")
    return int(float(value) > 0)


class _ImageDataset(Dataset):
    def __init__(self, dataset, transform) -> None:
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.transform(self.dataset[index]["image"].convert("RGB"))


@torch.no_grad()
def _resnet_features(dataset, cache_path: Path, batch_size: int, device: torch.device) -> np.ndarray:
    if cache_path.exists():
        return np.load(cache_path)
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2
    backbone = resnet50(weights=weights)
    backbone.fc = torch.nn.Identity()
    backbone.eval().to(device)
    loader = DataLoader(_ImageDataset(dataset, weights.transforms()), batch_size=batch_size, num_workers=0)
    values = [backbone(batch.to(device)).cpu().numpy() for batch in loader]
    features = np.concatenate(values).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, features)
    return features


def load_celebamask_hq(
    seed: int,
    cache_dir: str = "data/cache/celebamask_hq",
    revision: str | None = None,
    batch_size: int = 32,
    pca_components: int = 128,
    label_noise: float = 0.2,
    imbalance_ratio: int = 1,
    device: str = "cuda",
) -> PreparedData:
    from datasets import load_dataset
    from sklearn.decomposition import PCA

    options = {"cache_dir": cache_dir}
    if revision:
        options["revision"] = revision
    dataset_dict = load_dataset(DATASET_ID, **options)
    dataset = dataset_dict[next(iter(dataset_dict))]
    labels = np.asarray([_smiling_value(dataset[index]) for index in range(len(dataset))], dtype=np.int64)
    manifest = four_way_split(len(labels), seed, labels=labels, dataset="celebamask_hq")
    rng = np.random.default_rng(seed)
    train_indices = np.asarray(manifest.indices["lower_train"])
    selected_train = train_indices
    if imbalance_ratio > 1:
        positive = train_indices[labels[train_indices] == 1]
        negative = train_indices[labels[train_indices] == 0]
        positive = rng.choice(positive, max(1, len(negative) // imbalance_ratio), replace=False)
        selected_train = rng.permutation(np.concatenate([negative, positive]))

    resolved_device = torch.device("cuda" if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    raw_features = _resnet_features(
        dataset, Path(cache_dir) / "resnet50_imagenet1k_v2.npy", batch_size, resolved_device
    )
    pca = PCA(n_components=pca_components, svd_solver="randomized", random_state=seed)
    pca.fit(raw_features[selected_train])
    features = pca.transform(raw_features).astype(np.float32)
    noisy_labels = labels.copy()
    noisy_count = int(round(len(selected_train) * label_noise))
    noisy_indices = np.asarray([], dtype=int)
    if noisy_count:
        noisy_indices = rng.choice(selected_train, noisy_count, replace=False)
        noisy_labels[noisy_indices] = 1 - noisy_labels[noisy_indices]

    data_indices = dict(manifest.indices)
    data_indices["lower_train"] = selected_train.astype(int).tolist()
    datasets = {
        name: ArrayDataset(features[indices], noisy_labels[indices] if name == "lower_train" else labels[indices], indices)
        for name, values in data_indices.items()
        for indices in [np.asarray(values)]
    }
    groups = _automatic_groups(features[selected_train], 12, seed)
    return PreparedData(
        datasets=datasets,
        manifest=manifest,
        concept_groups=groups,
        task="classification",
        num_outputs=2,
        source_note=(
            f"Hugging Face: {DATASET_ID}；冻结 ImageNet-1K V2 ResNet-50；"
            "数据卡和许可证信息不完整，使用前须自行核验"
        ),
        preprocessing={
            "resnet_weights": "IMAGENET1K_V2",
            "pca_components": pca.components_.tolist(),
            "pca_mean": pca.mean_.tolist(),
            "concept_groups": groups,
        },
        manipulation={
            "imbalance_ratio": imbalance_ratio,
            "selected_lower_train_indices": selected_train.astype(int).tolist(),
            "label_noise": label_noise,
            "noisy_indices": noisy_indices.astype(int).tolist(),
        },
    )
