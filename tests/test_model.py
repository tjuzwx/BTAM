import torch

from models.batm_taylor_network import BATM_TaylorNetwork


def test_batm_classification_shape_and_concept_normalization():
    model = BATM_TaylorNetwork(
        num_inputs=6,
        num_outputs=3,
        concept_groups=[[0, 1], [2, 3], [4, 5]],
        hidden_dims=[8, 8, 4],
        order=3,
        rank=2,
    )
    x = torch.randn(7, 6)
    raw = model.encode_raw(x)
    mean = raw.mean(0)
    std = raw.std(0, correction=0).clamp_min(1e-6)
    model.set_concept_normalization(mean, std)

    logits, concepts = model(x)

    assert logits.shape == (7, 3)
    assert concepts.shape == (7, 3)
    assert torch.allclose(concepts.mean(0), torch.zeros(3), atol=1e-5)
    assert torch.allclose(concepts.std(0, correction=0), torch.ones(3), atol=1e-5)


def test_batm_regression_returns_one_value_per_sample():
    model = BATM_TaylorNetwork(
        num_inputs=4,
        num_outputs=1,
        concept_groups=[[0], [1], [2], [3]],
        hidden_dims=[8, 4],
        order=2,
        rank=2,
    )

    prediction, concepts = model(torch.randn(5, 4))

    assert prediction.shape == (5,)
    assert concepts.shape == (5, 4)


def test_paper_tucker_head_parameter_count():
    model = BATM_TaylorNetwork(
        num_inputs=6,
        num_outputs=1,
        concept_groups=None,
        encode_concepts=False,
        order=3,
        rank=8,
    )

    count = sum(parameter.numel() for parameter in model.taylor_head.parameters())

    assert count == 4985
