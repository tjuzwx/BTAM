from collections.abc import Callable

import torch
from torch import nn
from torch.func import functional_call


class MetaModule(nn.Module):
    def params(self):
        return self.parameters()


class MetaWeightNet(MetaModule):
    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int | None = None,
        output_size: int = 1,
        hidden_dims: tuple[int, int] = (32, 16),
    ) -> None:
        super().__init__()
        if hidden_size is not None:
            hidden_dims = (hidden_size, 16)
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_dims[0]),
            nn.ReLU(),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], output_size),
            nn.Sigmoid(),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        linear_layers = [layer for layer in self.network if isinstance(layer, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(linear_layers[-1].weight)
        nn.init.zeros_(linear_layers[-1].bias)

    def forward(self, loss: torch.Tensor) -> torch.Tensor:
        return self.network(loss)


class ConstantWeightNet(MetaModule):
    def forward(self, loss: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(loss[..., :1])


class ConditionalWeightNet(MetaModule):
    def __init__(self, input_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        for layer in self.network:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)
        nn.init.xavier_normal_(self.network[-2].weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.network(values)


class BilevelTrainer:
    def __init__(
        self,
        lower_model: nn.Module,
        upper_model: nn.Module,
        lower_optimizer: torch.optim.Optimizer,
        upper_optimizer: torch.optim.Optimizer | None,
        criterion: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        lower_lr: float,
        regularization: float = 0.0,
        task: str = "regression",
        device: torch.device | str = "cpu",
        conditional_weight: bool = False,
    ) -> None:
        self.lower_model = lower_model
        self.upper_model = upper_model
        self.lower_optimizer = lower_optimizer
        self.upper_optimizer = upper_optimizer
        self.criterion = criterion
        self.lower_lr = float(lower_lr)
        self.regularization = float(regularization)
        self.task = task
        self.device = torch.device(device)
        self.conditional_weight = conditional_weight

    def _prepare_batch(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = (value.to(self.device) for value in batch)
        if self.task == "classification":
            y = y.long().reshape(-1)
        else:
            y = y.float().reshape(-1)
        return x.float(), y

    def _cost(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        cost = self.criterion(prediction, target)
        return cost.reshape(cost.shape[0], -1).mean(dim=1) if cost.ndim > 1 else cost

    def _regularization_loss(self) -> torch.Tensor:
        return self.regularization * self.lower_model.first_layer_l2()

    def _weight_input(
        self, cost: torch.Tensor, target: torch.Tensor, concepts: torch.Tensor
    ) -> torch.Tensor:
        if not self.conditional_weight:
            return cost.detach().unsqueeze(1)
        return torch.cat(
            [cost.detach().unsqueeze(1), target.detach().float().unsqueeze(1), concepts.detach()], dim=1
        )

    def step(
        self,
        train_batch: tuple[torch.Tensor, torch.Tensor],
        meta_batch: tuple[torch.Tensor, torch.Tensor],
    ) -> dict[str, float | bool]:
        self.lower_model.train()
        self.upper_model.train()
        x_train, y_train = self._prepare_batch(train_batch)
        x_meta, y_meta = self._prepare_batch(meta_batch)

        old_prediction, old_concepts = self.lower_model(x_train)
        old_cost = self._cost(old_prediction, y_train)
        weight_input = self._weight_input(old_cost, y_train, old_concepts)
        virtual_weights = self.upper_model(weight_input).squeeze(1)
        virtual_objective = (virtual_weights * old_cost).mean() + self._regularization_loss()

        named_parameters = dict(self.lower_model.named_parameters())
        gradients = torch.autograd.grad(
            virtual_objective,
            tuple(named_parameters.values()),
            create_graph=True,
        )
        virtual_parameters = {
            name: parameter - self.lower_lr * gradient
            for (name, parameter), gradient in zip(named_parameters.items(), gradients)
        }
        meta_prediction, _ = functional_call(self.lower_model, virtual_parameters, (x_meta,))
        meta_loss = self._cost(meta_prediction, y_meta).mean()

        if self.upper_optimizer is not None:
            self.upper_optimizer.zero_grad()
            meta_loss.backward()
            self.upper_optimizer.step()

        with torch.no_grad():
            actual_weights = self.upper_model(weight_input).squeeze(1)
        actual_prediction, _ = self.lower_model(x_train)
        actual_cost = self._cost(actual_prediction, y_train)
        regularization_loss = self._regularization_loss()
        actual_objective = (actual_weights * actual_cost).mean() + regularization_loss
        self.lower_optimizer.zero_grad()
        actual_objective.backward()
        self.lower_optimizer.step()

        return {
            "lower_loss": float(actual_objective.detach()),
            "weighted_loss": float((actual_weights * actual_cost).mean().detach()),
            "regularization_loss": float(regularization_loss.detach()),
            "meta_loss": float(meta_loss.detach()),
            "weight_mean": float(actual_weights.mean()),
            "weight_sum": float(actual_weights.sum()),
            "virtual_parameters_applied": False,
        }
