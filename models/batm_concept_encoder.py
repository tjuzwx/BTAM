from collections.abc import Sequence

import torch
from torch import nn


class BATM_ConceptEncoder(nn.Module):
    def __init__(
        self,
        num_inputs: int,
        concept_groups: Sequence[Sequence[int]] | None = None,
        hidden_dims: Sequence[int] = (64, 64, 32),
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        groups = concept_groups or [[index] for index in range(num_inputs)]
        self.concept_groups = [tuple(int(index) for index in group) for group in groups]
        if not self.concept_groups or any(not group for group in self.concept_groups):
            raise ValueError("概念分组不能为空")
        flattened = [index for group in self.concept_groups for index in group]
        if min(flattened) < 0 or max(flattened) >= num_inputs:
            raise ValueError("概念分组包含越界特征索引")
        if sorted(flattened) != list(range(num_inputs)):
            raise ValueError("概念分组必须互斥并完整覆盖全部特征")

        self.encoders = nn.ModuleList(
            [self._build_encoder(len(group), hidden_dims, negative_slope) for group in self.concept_groups]
        )
        self.register_buffer("concept_mean", torch.zeros(len(self.concept_groups)))
        self.register_buffer("concept_std", torch.ones(len(self.concept_groups)))
        self._reset_parameters(negative_slope)

    @staticmethod
    def _build_encoder(input_dim: int, hidden_dims: Sequence[int], negative_slope: float) -> nn.Sequential:
        layers: list[nn.Module] = []
        current_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.extend([nn.Linear(current_dim, int(hidden_dim)), nn.LeakyReLU(negative_slope)])
            current_dim = int(hidden_dim)
        layers.append(nn.Linear(current_dim, 1))
        return nn.Sequential(*layers)

    def _reset_parameters(self, negative_slope: float) -> None:
        for encoder in self.encoders:
            linear_layers = [layer for layer in encoder if isinstance(layer, nn.Linear)]
            for layer in linear_layers[:-1]:
                nn.init.kaiming_normal_(layer.weight, a=negative_slope, nonlinearity="leaky_relu")
                nn.init.zeros_(layer.bias)
            nn.init.xavier_normal_(linear_layers[-1].weight)
            nn.init.zeros_(linear_layers[-1].bias)

    @property
    def num_concepts(self) -> int:
        return len(self.concept_groups)

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        values = [encoder(x[:, group]).squeeze(-1) for encoder, group in zip(self.encoders, self.concept_groups)]
        return torch.stack(values, dim=1)

    @torch.no_grad()
    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        mean = mean.to(device=self.concept_mean.device, dtype=self.concept_mean.dtype)
        std = std.to(device=self.concept_std.device, dtype=self.concept_std.dtype).clamp_min(1e-6)
        if mean.shape != self.concept_mean.shape or std.shape != self.concept_std.shape:
            raise ValueError("概念标准化统计量维度不匹配")
        self.concept_mean.copy_(mean)
        self.concept_std.copy_(std)

    def first_layer_l2(self) -> torch.Tensor:
        return 0.5 * sum(encoder[0].weight.square().sum() for encoder in self.encoders)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.encode_raw(x)
        return (raw - self.concept_mean) / self.concept_std
