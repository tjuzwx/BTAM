import json

import numpy as np
import pytest

from data.data_loader import (
    SplitManifest,
    four_way_split,
    generate_synthetic_classification,
    generate_synthetic_regression,
)
from data.real_data import PaperDatasetUnavailableError, load_tabular_dataset


def test_four_way_split_is_disjoint_complete_and_deterministic(tmp_path):
    labels = np.repeat(np.arange(10), 100)

    first = four_way_split(len(labels), seed=185, labels=labels)
    repeated = four_way_split(len(labels), seed=185, labels=labels)
    different = four_way_split(len(labels), seed=30, labels=labels)

    assert first.indices == repeated.indices
    assert first.indices != different.indices
    assert [len(first.indices[name]) for name in ("lower_train", "meta", "tune", "test")] == [700, 100, 100, 100]
    merged = [index for values in first.indices.values() for index in values]
    assert len(merged) == len(set(merged)) == 1000
    assert sorted(merged) == list(range(1000))

    path = tmp_path / "split.json"
    first.save(path)
    restored = SplitManifest.load(path)
    assert restored == first
    assert json.loads(path.read_text(encoding="utf-8"))["seed"] == 185


def test_pollution_and_label_noise_only_touch_lower_train():
    regression = generate_synthetic_regression(seed=30, pollution_rate=0.3)
    classification = generate_synthetic_classification(
        seed=30, label_noise=0.2, imbalance_ratio=10, sample_count=1000
    )

    regression_train = set(regression.manifest.indices["lower_train"])
    classification_train = set(classification.manifest.indices["lower_train"])
    assert set(regression.manipulation["polluted_indices"]) <= regression_train
    assert set(classification.manipulation["noisy_indices"]) <= classification_train
    assert set(classification.manipulation["selected_lower_train_indices"]) <= classification_train


def test_missing_paper_table_fails_instead_of_using_surrogate():
    with pytest.raises(PaperDatasetUnavailableError, match="论文等价"):
        load_tabular_dataset("cme", seed=185)
