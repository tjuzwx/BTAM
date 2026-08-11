import torch
from torch import nn

from models.batm_taylor_network import BATM_TaylorNetwork
from optimizer.bilevel_optimizer import BilevelTrainer, MetaWeightNet


def test_bilevel_step_updates_both_levels_without_weight_normalization():
    torch.manual_seed(7)
    lower = BATM_TaylorNetwork(
        num_inputs=2,
        num_outputs=1,
        encode_concepts=False,
        order=1,
        rank=2,
    )
    upper = MetaWeightNet()
    trainer = BilevelTrainer(
        lower_model=lower,
        upper_model=upper,
        lower_optimizer=torch.optim.AdamW(lower.parameters(), lr=1e-3, weight_decay=0.0),
        upper_optimizer=torch.optim.Adam(upper.parameters(), lr=1e-3, weight_decay=0.0),
        criterion=nn.MSELoss(reduction="none"),
        lower_lr=1e-3,
        regularization=1e-3,
        task="regression",
    )
    train_batch = (torch.randn(8, 2), torch.randn(8))
    meta_batch = (torch.randn(8, 2), torch.randn(8))
    lower_before = [p.detach().clone() for p in lower.parameters()]
    upper_before = [p.detach().clone() for p in upper.parameters()]

    result = trainer.step(train_batch, meta_batch)

    assert any(not torch.equal(a, b) for a, b in zip(lower_before, lower.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(upper_before, upper.parameters()))
    assert result["weight_sum"] != torch.tensor(1.0).item()
    assert result["virtual_parameters_applied"] is False


def test_actual_lower_gradient_treats_sample_weights_as_constants():
    class TinyLower(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(0.5))

        def forward(self, x):
            prediction = x[:, 0] * self.weight
            return prediction, x

        def first_layer_l2(self):
            return self.weight.new_zeros(())

    lower = TinyLower()
    upper = nn.Sigmoid()
    learning_rate = 0.1
    trainer = BilevelTrainer(
        lower_model=lower,
        upper_model=upper,
        lower_optimizer=torch.optim.SGD(lower.parameters(), lr=learning_rate),
        upper_optimizer=None,
        criterion=nn.MSELoss(reduction="none"),
        lower_lr=learning_rate,
        task="regression",
    )
    x = torch.tensor([[1.0], [2.0]])
    y = torch.tensor([0.0, 0.0])
    old_prediction = x[:, 0] * lower.weight.detach()
    old_cost = old_prediction.square()
    weights = torch.sigmoid(old_cost)
    expected_gradient = torch.mean(weights * 2 * old_prediction * x[:, 0])
    expected_weight = lower.weight.detach() - learning_rate * expected_gradient

    trainer.step((x, y), (x, y))

    assert torch.allclose(lower.weight.detach(), expected_weight, atol=1e-7)
