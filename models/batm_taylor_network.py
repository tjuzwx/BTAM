from collections.abc import Sequence
from string import ascii_lowercase

import torch
from torch import nn

from models.batm_concept_encoder import BATM_ConceptEncoder


class _TuckerTerm(nn.Module):
    def __init__(self, in_features: int, out_features: int, degree: int, rank: int) -> None:
        super().__init__()
        self.degree = degree
        self.output_factor = nn.Parameter(torch.empty(out_features, rank))
        self.input_factors = nn.ParameterList(
            [nn.Parameter(torch.empty(in_features, rank)) for _ in range(degree)]
        )
        self.core = nn.Parameter(torch.empty((rank,) * (degree + 1)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.output_factor)
        for factor in self.input_factors:
            nn.init.xavier_normal_(factor)
        nn.init.xavier_normal_(self.core)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        if self.degree > len(ascii_lowercase) - 2:
            raise ValueError("Taylor 阶数过高")
        mode_names = ascii_lowercase[: self.degree]
        equation = [f"oq,q{mode_names}"]
        operands: list[torch.Tensor] = [self.output_factor, self.core]
        for mode_name, factor in zip(mode_names, self.input_factors):
            equation.append(f"n{mode_name}")
            operands.append(delta @ factor)
        return torch.einsum(",".join(equation) + "->no", *operands)


class BATM_Fast_Tucker_Taylor(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        X0: torch.Tensor | None = None,
        order: int = 3,
        rank: int = 8,
        initial: str = "Xavier",
    ) -> None:
        super().__init__()
        if order < 1 or rank < 1:
            raise ValueError("Taylor 阶数和 Tucker 秩必须为正整数")
        self.order = int(order)
        self.rank = int(rank)
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.const = nn.Parameter(torch.zeros(out_features))
        self.terms = nn.ModuleList(
            [_TuckerTerm(in_features, out_features, degree, rank) for degree in range(1, order + 1)]
        )
        center = torch.zeros(in_features) if X0 is None else torch.as_tensor(X0, dtype=torch.float32)
        if center.numel() == 1:
            center = center.expand(in_features).clone()
        if center.shape != (in_features,):
            raise ValueError("Taylor 展开中心维度不匹配")
        self.register_buffer("X0", center)

    @property
    def Os(self) -> list[nn.Parameter]:
        return [term.output_factor for term in self.terms]

    @property
    def Is(self) -> list[nn.ParameterList]:
        return [term.input_factors for term in self.terms]

    @property
    def Gs(self) -> list[nn.Parameter]:
        return [term.core for term in self.terms]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_vector = x.ndim == 1
        if is_vector:
            x = x.unsqueeze(0)
        if x.ndim != 2 or x.shape[1] != self.in_features:
            raise ValueError("Taylor 头输入维度不匹配")
        delta = x - self.X0
        output = self.const.unsqueeze(0).expand(x.shape[0], -1)
        for term in self.terms:
            output = output + term(delta)
        return output.squeeze(0) if is_vector else output


class BATM_Full_Taylor(nn.Module):
    def __init__(self, in_features: int, out_features: int, order: int = 3) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.order = order
        self.const = nn.Parameter(torch.zeros(out_features))
        self.coefficients = nn.ParameterList(
            [nn.Parameter(torch.empty((out_features,) + (in_features,) * degree)) for degree in range(1, order + 1)]
        )
        self.register_buffer("X0", torch.zeros(in_features))
        for coefficient in self.coefficients:
            nn.init.xavier_normal_(coefficient.reshape(out_features, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = x - self.X0
        output = self.const.unsqueeze(0).expand(x.shape[0], -1)
        for degree, coefficient in enumerate(self.coefficients, start=1):
            modes = ascii_lowercase[:degree]
            equation = f"o{modes}," + ",".join(f"n{mode}" for mode in modes) + "->no"
            output = output + torch.einsum(equation, coefficient, *([delta] * degree))
        return output


class BATM_TaylorNetwork(nn.Module):
    def __init__(
        self,
        num_inputs: int,
        num_outputs: int,
        concept_groups: Sequence[Sequence[int]] | None = None,
        input_layer: str = "linear",
        hidden_dims: Sequence[int] = (64, 64, 32),
        order: int = 3,
        rank: int = 8,
        initial: str = "Xavier",
        concept_dropout: float = 0.0,
        batchnorm: bool = False,
        encode_concepts: bool = True,
        output_penalty: float = 0.0,
        use_tucker: bool = True,
    ) -> None:
        super().__init__()
        if input_layer != "linear":
            raise ValueError("论文主模型仅使用线性层概念编码器")
        if concept_dropout != 0.0 or batchnorm:
            raise ValueError("论文主模型不使用 Dropout 或 BatchNorm")
        self.num_outputs = int(num_outputs)
        self.encode_concepts = bool(encode_concepts)
        self.output_penalty = float(output_penalty)
        self.concept_encoder = (
            BATM_ConceptEncoder(num_inputs, concept_groups, hidden_dims) if self.encode_concepts else None
        )
        num_concepts = self.concept_encoder.num_concepts if self.concept_encoder else num_inputs
        head_type = BATM_Fast_Tucker_Taylor if use_tucker else BATM_Full_Taylor
        head_kwargs = {"rank": rank, "initial": initial} if use_tucker else {}
        self.taylor_head = head_type(num_concepts, num_outputs, order=order, **head_kwargs)

    def params(self):
        return self.parameters()

    def encode_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.concept_encoder.encode_raw(x) if self.concept_encoder else x

    @torch.no_grad()
    def set_concept_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        if self.concept_encoder:
            self.concept_encoder.set_normalization(mean, std)

    def first_layer_l2(self) -> torch.Tensor:
        if self.concept_encoder:
            return self.concept_encoder.first_layer_l2()
        return next(self.parameters()).new_zeros(())

    def regularization_loss(self, concepts: torch.Tensor | None = None) -> torch.Tensor:
        return self.output_penalty * self.first_layer_l2()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        concepts = self.concept_encoder(x) if self.concept_encoder else x
        output = self.taylor_head(concepts)
        if self.num_outputs == 1:
            output = output.squeeze(-1)
        return output, concepts
