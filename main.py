from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from data.data_loader import (
    PreparedData,
    generate_synthetic_classification,
    generate_synthetic_regression,
)
from models.batm_taylor_network import BATM_TaylorNetwork
from optimizer.bilevel_optimizer import (
    BilevelTrainer,
    ConditionalWeightNet,
    ConstantWeightNet,
    MetaWeightNet,
)
from utils.training_utils import (
    EarlyStopping,
    aggregate_runs,
    evaluate,
    recompute_concept_normalization,
    seed_everything,
    task_metrics,
)


PAPER_SEEDS = [185, 30, 0, 780, 854, 52, 91, 1, 414, 382]


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    paths = [root / "main.py"]
    for directory in ("models", "optimizer", "data", "utils", "experiments", "configs"):
        paths.extend(sorted((root / directory).glob("*.py")))
        paths.extend(sorted((root / directory).glob("*.yaml")))
    for path in sorted(set(paths)):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="双层可加 Taylor 模型（BATM）")
    parser.add_argument("--config", required=True, help="YAML 配置文件")
    parser.add_argument("--device", default=None, help="覆盖配置中的运行设备")
    return parser.parse_args()


def load_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("配置文件顶层必须是映射")
    return config


def _make_data(config: dict[str, Any], seed: int) -> list[PreparedData]:
    data_config = config["data"]
    name = data_config["name"].lower()
    if name == "synthetic_regression":
        return [
            generate_synthetic_regression(
                seed=seed,
                noise=str(data_config.get("base_noise", "A")),
                pollution_rate=float(data_config.get("pollution_rate", 0.0)),
                sample_count=int(data_config.get("sample_count", 200)),
                feature_count=int(data_config.get("feature_count", 100)),
            )
        ]
    if name == "synthetic_classification":
        return [
            generate_synthetic_classification(
                seed=seed,
                label_noise=float(data_config.get("label_noise", 0.0)),
                imbalance_ratio=int(data_config.get("imbalance_ratio", 1)),
                sample_count=int(data_config.get("sample_count", 10_000)),
                feature_count=int(data_config.get("feature_count", 100)),
            )
        ]
    if name == "mnist":
        from data.mnist import load_mnist

        return [load_mnist(seed=seed, **data_config.get("source", {}))]
    if name == "celebamask_hq":
        from data.celebamask_hq import load_celebamask_hq

        return [load_celebamask_hq(seed=seed, **data_config.get("source", {}))]

    from data.real_data import load_tabular_dataset

    source = dict(data_config.get("source", {}))
    source.setdefault("pollution_rate", float(data_config.get("pollution_rate", 0.0)))
    return load_tabular_dataset(name=name, seed=seed, **source)


def _build_models(config: dict[str, Any], data: PreparedData, device: torch.device):
    model_config = config["model"]
    input_count = int(data.datasets["lower_train"].x.shape[1])
    ablation = str(config.get("ablation", "batm")).lower()
    lower_model = BATM_TaylorNetwork(
        num_inputs=input_count,
        num_outputs=data.num_outputs,
        concept_groups=data.concept_groups,
        hidden_dims=tuple(model_config.get("hidden_dims", [64, 64, 32])),
        order=int(model_config.get("order", 3)),
        rank=int(model_config.get("rank", 8)),
        encode_concepts=ablation != "no_concept",
        use_tucker=ablation != "no_tucker",
        concept_dropout=0.0,
        batchnorm=False,
    ).to(device)
    if ablation == "no_upper":
        upper_model = ConstantWeightNet().to(device)
    elif ablation == "cond_weight":
        concept_count = input_count if lower_model.concept_encoder is None else lower_model.concept_encoder.num_concepts
        upper_model = ConditionalWeightNet(input_size=concept_count + 2).to(device)
    else:
        upper_model = MetaWeightNet().to(device)
    return lower_model, upper_model


def _criterion(task: str):
    return nn.MSELoss(reduction="none") if task == "regression" else nn.CrossEntropyLoss(reduction="none")


def _loader(dataset, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator, num_workers=0)


def _train_trial(
    config: dict[str, Any],
    data: PreparedData,
    seed: int,
    regularization: float,
    trial_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    optimization = config["optimization"]
    batch_size = int(optimization.get("batch_size", 64))
    lower, upper = _build_models(config, data, device)
    lower_optimizer = AdamW(
        lower.parameters(),
        lr=float(optimization.get("lower_lr", 1e-4)),
        weight_decay=0.0,
    )
    upper_parameters = list(upper.parameters())
    upper_optimizer = (
        Adam(upper_parameters, lr=float(optimization.get("upper_lr", 1e-3)), weight_decay=0.0)
        if upper_parameters
        else None
    )
    scheduler_config = optimization.get("scheduler", {})
    scheduler_enabled = scheduler_config.get("type", "reduce_on_plateau") == "reduce_on_plateau"
    lower_scheduler = (
        ReduceLROnPlateau(
            lower_optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 10)),
            threshold=float(scheduler_config.get("threshold", 0.0)),
            min_lr=float(scheduler_config.get("lower_min_lr", 1e-7)),
        )
        if scheduler_enabled
        else None
    )
    upper_scheduler = (
        ReduceLROnPlateau(
            upper_optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 10)),
            threshold=float(scheduler_config.get("threshold", 0.0)),
            min_lr=float(scheduler_config.get("upper_min_lr", 1e-6)),
        )
        if scheduler_enabled and upper_optimizer is not None
        else None
    )
    criterion = _criterion(data.task)
    trainer = BilevelTrainer(
        lower_model=lower,
        upper_model=upper,
        lower_optimizer=lower_optimizer,
        upper_optimizer=upper_optimizer,
        criterion=criterion,
        lower_lr=float(optimization.get("lower_lr", 1e-4)),
        regularization=0.0 if str(config.get("ablation", "batm")).lower() == "batm_minus" else regularization,
        task=data.task,
        device=device,
        conditional_weight=str(config.get("ablation", "batm")).lower() == "cond_weight",
    )
    train_loader = _loader(data.datasets["lower_train"], batch_size, True, seed)
    statistics_loader = _loader(data.datasets["lower_train"], batch_size, False, seed)
    tune_loader = _loader(data.datasets["tune"], batch_size, False, seed)
    checkpoint_path = trial_dir / "best.pt"
    stopper = EarlyStopping(
        patience=int(optimization.get("patience", 20)),
        min_delta=float(optimization.get("min_delta", 0.0)),
    )
    history = []
    meta_generator = torch.Generator().manual_seed(seed + 1)

    for epoch in range(1, int(optimization.get("max_epochs", 200)) + 1):
        trainer.lower_lr = float(lower_optimizer.param_groups[0]["lr"])
        recompute_concept_normalization(lower, statistics_loader, device)
        logs = []
        for train_batch in train_loader:
            meta_indices = torch.randint(
                len(data.datasets["meta"]),
                (len(train_batch[0]),),
                generator=meta_generator,
            )
            meta_batch = (
                data.datasets["meta"].x[meta_indices],
                data.datasets["meta"].y[meta_indices],
            )
            logs.append(trainer.step(train_batch, meta_batch))
        tune_result = evaluate(lower, tune_loader, criterion, data.task, device)
        if lower_scheduler is not None:
            lower_scheduler.step(tune_result["loss"])
        if upper_scheduler is not None:
            upper_scheduler.step(tune_result["loss"])
        epoch_record = {
            "epoch": epoch,
            "tune_loss": tune_result["loss"],
            "lower_loss": float(np.mean([record["lower_loss"] for record in logs])),
            "meta_loss": float(np.mean([record["meta_loss"] for record in logs])),
            "weight_mean": float(np.mean([record["weight_mean"] for record in logs])),
            "lower_lr": float(lower_optimizer.param_groups[0]["lr"]),
            "upper_lr": (
                float(upper_optimizer.param_groups[0]["lr"]) if upper_optimizer is not None else 0.0
            ),
        }
        history.append(epoch_record)
        trial_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "lower_model": lower.state_dict(),
                "upper_model": upper.state_dict(),
                "regularization": regularization,
                "seed": seed,
                "epoch": epoch,
                "lower_optimizer": lower_optimizer.state_dict(),
                "upper_optimizer": upper_optimizer.state_dict() if upper_optimizer is not None else None,
                "lower_scheduler": lower_scheduler.state_dict() if lower_scheduler is not None else None,
                "upper_scheduler": upper_scheduler.state_dict() if upper_scheduler is not None else None,
            },
            trial_dir / "last.pt",
        )
        should_stop = stopper.update(
            tune_result["loss"],
            epoch,
            {
                "lower_model": lower.state_dict(),
                "upper_model": upper.state_dict(),
                "regularization": regularization,
                "seed": seed,
                "lower_optimizer": lower_optimizer.state_dict(),
                "upper_optimizer": upper_optimizer.state_dict() if upper_optimizer is not None else None,
                "lower_scheduler": lower_scheduler.state_dict() if lower_scheduler is not None else None,
                "upper_scheduler": upper_scheduler.state_dict() if upper_scheduler is not None else None,
            },
            checkpoint_path,
        )
        if should_stop:
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    lower.load_state_dict(checkpoint["lower_model"])
    upper.load_state_dict(checkpoint["upper_model"])
    trial_dir.mkdir(parents=True, exist_ok=True)
    (trial_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "lower": lower,
        "upper": upper,
        "criterion": criterion,
        "tune_loss": stopper.best_loss,
        "best_epoch": stopper.best_epoch,
        "checkpoint": checkpoint_path,
    }


def _write_predictions(
    path: Path,
    sample_ids: np.ndarray,
    result: dict[str, Any],
    task: str,
    target_mean: float | None = None,
    target_std: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = np.asarray(result["predictions"])
    targets = np.asarray(result["targets"])
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if task == "regression":
            columns = ["sample_id", "target", "prediction"]
            if target_mean is not None and target_std is not None:
                columns.extend(["target_original", "prediction_original"])
        else:
            probabilities = np.exp(predictions - predictions.max(axis=1, keepdims=True))
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            columns = ["sample_id", "target", "predicted_label"]
            columns.extend(f"logit_{index}" for index in range(predictions.shape[1]))
            columns.extend(f"probability_{index}" for index in range(predictions.shape[1]))
        writer.writerow(columns)
        for row, (index, target, prediction) in enumerate(zip(sample_ids, targets, predictions)):
            if task == "regression":
                values = [int(index), float(target), float(prediction)]
                if target_mean is not None and target_std is not None:
                    values.extend(
                        [
                            float(target * target_std + target_mean),
                            float(prediction * target_std + target_mean),
                        ]
                    )
            else:
                values = [
                    int(index),
                    int(target),
                    int(np.argmax(prediction)),
                    *prediction.tolist(),
                    *probabilities[row].tolist(),
                ]
            writer.writerow(values)


def _run_fold(
    config: dict[str, Any], data: PreparedData, seed: int, fold_dir: Path, device: torch.device
) -> dict[str, Any]:
    data.manifest.save(fold_dir / "split_manifest.json")
    (fold_dir / "run_config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "outer_fold": data.manifest.outer_fold,
                "config": config,
                "source_sha256": _source_fingerprint(),
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if data.preprocessing is not None:
        (fold_dir / "preprocessing.json").write_text(
            json.dumps(data.preprocessing, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    if data.manipulation is not None:
        (fold_dir / "data_manipulation.json").write_text(
            json.dumps(data.manipulation, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    lambda_values = [float(value) for value in config["optimization"].get("lambda_values", [1e-3])]
    if str(config.get("ablation", "batm")).lower() == "batm_minus":
        lambda_values = [0.0]
    best_trial = None
    search_records = []
    for regularization in lambda_values:
        trial_name = f"lambda_{regularization:.0e}"
        trial = _train_trial(config, data, seed, regularization, fold_dir / trial_name, device)
        search_records.append(
            {"lambda": regularization, "tune_loss": trial["tune_loss"], "best_epoch": trial["best_epoch"]}
        )
        if best_trial is None or trial["tune_loss"] < best_trial["tune_loss"]:
            best_trial = {**trial, "lambda": regularization}
    assert best_trial is not None
    (fold_dir / "lambda_search.json").write_text(
        json.dumps(search_records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    test_loader = _loader(
        data.datasets["test"], int(config["optimization"].get("batch_size", 64)), False, seed
    )
    test_result = evaluate(best_trial["lower"], test_loader, best_trial["criterion"], data.task, device)
    _write_predictions(
        fold_dir / "test_predictions.csv",
        data.datasets["test"].sample_ids,
        test_result,
        data.task,
        data.target_mean,
        data.target_std,
    )
    metrics = dict(test_result["metrics"])
    if data.task == "regression" and data.target_mean is not None and data.target_std is not None:
        original_predictions = test_result["predictions"] * data.target_std + data.target_mean
        original_targets = test_result["targets"] * data.target_std + data.target_mean
        original_metrics = task_metrics("regression", original_targets, original_predictions)
        metrics.update({f"original_{key}": value for key, value in original_metrics.items()})
    result = {
        "metrics": metrics,
        "selected_lambda": best_trial["lambda"],
        "best_epoch": best_trial["best_epoch"],
        "tune_loss": best_trial["tune_loss"],
        "test_loss": test_result["loss"],
        "paper_equivalent": data.paper_equivalent,
        "source_note": data.source_note,
    }
    (fold_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_experiments(config: dict[str, Any], device_override: str | None = None) -> dict[str, Any]:
    output_dir = Path(config.get("output_dir", "outputs/batm"))
    output_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(seed) for seed in config.get("seeds", PAPER_SEEDS)]
    requested_device = device_override or str(config.get("device", "cuda"))
    device = torch.device("cuda" if requested_device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    resolved = {
        **config,
        "seeds": seeds,
        "resolved_device": str(device),
        "source_sha256": _source_fingerprint(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
    }
    (output_dir / "resolved_config.json").write_text(
        json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    seed_results = []
    for seed in seeds:
        seed_everything(seed, deterministic=bool(config.get("deterministic", True)))
        folds = _make_data(config, seed)
        fold_results = [
            _run_fold(config, data, seed, output_dir / f"seed_{seed}" / f"fold_{fold_index}", device)
            for fold_index, data in enumerate(folds)
        ]
        metric_names = fold_results[0]["metrics"]
        seed_metrics = {
            name: float(np.mean([fold["metrics"][name] for fold in fold_results])) for name in metric_names
        }
        seed_record = {"seed": seed, "metrics": seed_metrics, "folds": fold_results}
        seed_results.append(seed_record)
        seed_path = output_dir / f"seed_{seed}" / "result.json"
        seed_path.write_text(json.dumps(seed_record, ensure_ascii=False, indent=2), encoding="utf-8")

    aggregate = aggregate_runs([record["metrics"] for record in seed_results])
    summary = {
        "seeds": seeds,
        "seed_results": seed_results,
        "aggregate": aggregate,
        "standard_deviation": "sample_ddof_1",
        "paper_table_recomputed": False,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = parse_args()
    summary = run_experiments(load_config(args.config), args.device)
    print(json.dumps(summary["aggregate"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
