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
        },
        "ablation": "batm",
    }

    summary = run_experiments(config)

    assert summary["seeds"] == [185]
    assert summary["aggregate"]["mse"]["count"] == 1
    assert (tmp_path / "seed_185" / "fold_0" / "split_manifest.json").exists()
    assert (tmp_path / "seed_185" / "fold_0" / "test_predictions.csv").exists()
    assert (tmp_path / "summary.json").exists()
