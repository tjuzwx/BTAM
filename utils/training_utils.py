from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


@torch.no_grad()
def recompute_concept_normalization(model: torch.nn.Module, loader, device: torch.device) -> None:
    if getattr(model, "concept_encoder", None) is None:
        return
    was_training = model.training
    model.eval()
    raw_concepts = []
    for x, _ in loader:
        raw_concepts.append(model.encode_raw(x.to(device).float()))
    values = torch.cat(raw_concepts, dim=0)
    model.set_concept_normalization(values.mean(0), values.std(0, correction=0).clamp_min(1e-6))
    model.train(was_training)


def task_metrics(task: str, targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    if task == "regression":
        residual = targets - predictions
        mse = float(np.mean(residual**2))
        denominator = float(np.sum((targets - targets.mean()) ** 2))
        r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0 else 0.0
        return {"mse": mse, "r2": r2}

    predicted_labels = predictions.argmax(axis=1)
    labels = np.unique(np.concatenate([targets.astype(int), predicted_labels.astype(int)]))
    f1_values = []
    for label in labels:
        true_positive = np.sum((targets == label) & (predicted_labels == label))
        false_positive = np.sum((targets != label) & (predicted_labels == label))
        false_negative = np.sum((targets == label) & (predicted_labels != label))
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1_values.append(2 * precision * recall / max(precision + recall, 1e-12))
    return {
        "accuracy": float(np.mean(predicted_labels == targets)),
        "macro_f1": float(np.mean(f1_values)),
    }


@torch.no_grad()
def evaluate(model, loader, criterion, task: str, device: torch.device) -> dict[str, Any]:
    model.eval()
    predictions = []
    targets = []
    costs = []
    for x, y in loader:
        x = x.to(device).float()
        y = y.to(device)
        y = y.long().reshape(-1) if task == "classification" else y.float().reshape(-1)
        prediction, _ = model(x)
        cost = criterion(prediction, y)
        if cost.ndim > 1:
            cost = cost.reshape(cost.shape[0], -1).mean(1)
        predictions.append(prediction.cpu().numpy())
        targets.append(y.cpu().numpy())
        costs.append(cost.cpu().numpy())
    prediction_array = np.concatenate(predictions)
    target_array = np.concatenate(targets)
    return {
        "loss": float(np.concatenate(costs).mean()),
        "predictions": prediction_array,
        "targets": target_array,
        "metrics": task_metrics(task, target_array, prediction_array),
    }


@dataclass
class EarlyStopping:
    patience: int = 20
    min_delta: float = 0.0
    best_loss: float = float("inf")
    best_epoch: int = 0
    bad_epochs: int = 0

    def update(self, loss: float, epoch: int, checkpoint: dict[str, Any], path: str | Path) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = float(loss)
            self.best_epoch = int(epoch)
            self.bad_epochs = 0
            payload = copy.deepcopy(checkpoint)
            payload["early_stopping"] = {
                "best_loss": self.best_loss,
                "best_epoch": self.best_epoch,
                "patience": self.patience,
                "min_delta": self.min_delta,
            }
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, path)
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def aggregate_runs(records: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not records:
        raise ValueError("没有可汇总的运行结果")
    result: dict[str, dict[str, float]] = {}
    for key in records[0]:
        values = np.asarray([record[key] for record in records], dtype=float)
        result[key] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "count": int(len(values)),
        }
    return result
