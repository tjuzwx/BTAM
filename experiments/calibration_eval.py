import argparse
import csv
import json
from pathlib import Path

import numpy as np


def calibration_metrics(logits: np.ndarray, labels: np.ndarray, bins: int = 15) -> dict:
    shifted = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == labels).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    mce = 0.0
    details = []
    for index in range(bins):
        selected = (confidence > edges[index]) & (confidence <= edges[index + 1])
        if not selected.any():
            continue
        gap = abs(float(correct[selected].mean()) - float(confidence[selected].mean()))
        ece += selected.mean() * gap
        mce = max(mce, gap)
        details.append({"bin": index, "count": int(selected.sum()), "gap": gap})
    return {"ece": float(ece), "mce": float(mce), "bins": details}


def main() -> None:
    parser = argparse.ArgumentParser(description="BATM 分类校准补充评估")
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--bins", type=int, default=15)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with Path(args.predictions).open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    logit_columns = [column for column in rows[0] if column.startswith("logit_")]
    logits = np.asarray([[float(row[column]) for column in logit_columns] for row in rows])
    labels = np.asarray([int(float(row["target"])) for row in rows])
    Path(args.output).write_text(
        json.dumps(calibration_metrics(logits, labels, args.bins), ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
