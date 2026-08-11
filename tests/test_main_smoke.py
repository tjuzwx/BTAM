import json

import torch

from main import run_experiments


def test_tiny_synthetic_experiment_runs_end_to_end(tmp_path):
    config = {
        "device": "cpu",
        "deterministic": True,
        "output_dir": str(tmp_path),
        "seeds": [185],
        "data": {
            "name": "synthetic_regression",
            "sample_count": 40,
            "feature_count": 8,
            "base_noise": "A",
            "pollution_rate": 0.1,
        },
        "model": {"hidden_dims": [4], "order": 1, "rank": 2},
        "optimization": {
            "upper_lr": 1e-3,
            "lower_lr": 1e-4,
            "batch_size": 16,
            "max_epochs": 2,
            "patience": 2,
            "min_delta": 0.0,
            "lambda_values": [1e-3],
            "scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 10,
                "threshold": 0.0,
                "upper_min_lr": 1e-6,
                "lower_min_lr": 1e-7,
            },
        },
        "ablation": "batm",
    }

    summary = run_experiments(config)

    assert summary["seeds"] == [185]
    assert summary["aggregate"]["mse"]["count"] == 1
    assert (tmp_path / "seed_185" / "fold_0" / "split_manifest.json").exists()
    assert (tmp_path / "seed_185" / "fold_0" / "test_predictions.csv").exists()
    assert (tmp_path / "summary.json").exists()
    trial = tmp_path / "seed_185" / "fold_0" / "lambda_1e-03"
    history = json.loads((trial / "history.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(trial / "best.pt")
    assert history[0]["upper_lr"] == 1e-3
    assert history[0]["lower_lr"] == 1e-4
    assert checkpoint["upper_scheduler"] is not None
    assert checkpoint["lower_scheduler"] is not None
