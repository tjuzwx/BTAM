from __future__ import annotations

from collections.abc import Sequence


def build_adni_preprocessor(
    continuous_columns: Sequence[str], categorical_columns: Sequence[str]
):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import MissingIndicator, SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    continuous = Pipeline(
        [
            ("median", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("continuous", continuous, list(continuous_columns)),
            ("continuous_missing", MissingIndicator(features="all"), list(continuous_columns)),
            ("categorical", categorical, list(categorical_columns)),
            ("categorical_missing", MissingIndicator(features="all"), list(categorical_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def fit_transform_adni(
    train_frame, other_frames, continuous_columns, categorical_columns, expected_features: int = 326
):
    preprocessor = build_adni_preprocessor(continuous_columns, categorical_columns)
    train = preprocessor.fit_transform(train_frame)
    others = [preprocessor.transform(frame) for frame in other_frames]
    if train.shape[1] != expected_features:
        raise ValueError(f"ADNI 论文输入应为 {expected_features} 维，当前预处理得到 {train.shape[1]} 维")
    return train, others, preprocessor
