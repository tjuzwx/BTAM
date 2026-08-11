import torch

from utils.training_utils import EarlyStopping, aggregate_runs


def test_early_stopping_saves_and_restores_best_state(tmp_path):
    model = torch.nn.Linear(1, 1)
    stopper = EarlyStopping(patience=2, min_delta=0.0)
    path = tmp_path / "best.pt"

    with torch.no_grad():
        model.weight.fill_(2.0)
    assert stopper.update(2.0, 1, {"lower_model": model.state_dict()}, path) is False
    with torch.no_grad():
        model.weight.fill_(1.0)
    assert stopper.update(1.0, 2, {"lower_model": model.state_dict()}, path) is False
    with torch.no_grad():
        model.weight.fill_(9.0)
    assert stopper.update(1.5, 3, {"lower_model": model.state_dict()}, path) is False
    assert stopper.update(1.6, 4, {"lower_model": model.state_dict()}, path) is True

    model.load_state_dict(torch.load(path)["lower_model"])
    assert model.weight.item() == 1.0
    assert stopper.best_epoch == 2


def test_ten_seed_aggregation_uses_sample_standard_deviation():
    records = [{"mse": float(value)} for value in range(10)]

    result = aggregate_runs(records)

    assert result["mse"]["count"] == 10
    assert result["mse"]["mean"] == 4.5
    assert abs(result["mse"]["std"] - 3.0276503541) < 1e-9
