from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import tqdm


@dataclass(frozen=True)
class ToyConfig:
    n_features: int
    n_hidden: int
    n_instances: int

    def to_dict(self) -> Dict[str, int]:
        return asdict(self)


def default_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: Optional[int]) -> None:
    if seed is None:
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _as_instance_feature_tensor(
    value: Optional[torch.Tensor],
    config: ToyConfig,
    device: torch.device,
) -> torch.Tensor:
    if value is None:
        value = torch.ones(())
    value = torch.as_tensor(value, dtype=torch.float32, device=device)

    if value.ndim == 0:
        value = value.reshape(1, 1)
    elif value.ndim == 1:
        if value.shape[0] == config.n_features:
            value = value.reshape(1, config.n_features)
        elif value.shape[0] == config.n_instances:
            value = value.reshape(config.n_instances, 1)
        elif value.shape[0] == 1:
            value = value.reshape(1, 1)
        else:
            raise ValueError(
                "1D tensors must have length 1, n_features, or n_instances; "
                f"got {value.shape[0]}"
            )
    elif value.ndim != 2:
        raise ValueError(f"Expected scalar, 1D, or 2D tensor; got {value.ndim}D")

    return torch.broadcast_to(value, (config.n_instances, config.n_features)).clone()


class ToyModel(nn.Module):
    """Tied-weight sparse feature reconstruction model from Toy Models.

    The model represents each feature with a vector in an n_hidden dimensional
    bottleneck, then reconstructs with the same weight matrix:

        h = W x
        x_hat = ReLU(W^T h + b)

    Multiple independent instances are trained in a single vectorized module.
    """

    def __init__(
        self,
        config: ToyConfig,
        feature_probability: Optional[torch.Tensor] = None,
        importance: Optional[torch.Tensor] = None,
        relu_output: bool = True,
        abs_target: bool = False,
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.relu_output = relu_output
        self.abs_target = abs_target
        self.device_value = torch.device(device) if device is not None else default_device()

        self.W = nn.Parameter(
            torch.empty(
                (config.n_instances, config.n_features, config.n_hidden),
                device=self.device_value,
            )
        )
        self.b_final = nn.Parameter(
            torch.zeros((config.n_instances, config.n_features), device=self.device_value)
        )
        self.reset_parameters()

        self.register_buffer(
            "feature_probability",
            _as_instance_feature_tensor(feature_probability, config, self.device_value),
        )
        self.register_buffer(
            "importance",
            _as_instance_feature_tensor(importance, config, self.device_value),
        )

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.W)
        nn.init.zeros_(self.b_final)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = torch.einsum("...if,ifh->...ih", features, self.W)
        out = torch.einsum("...ih,ifh->...if", hidden, self.W) + self.b_final
        if self.relu_output:
            out = F.relu(out)
        return out

    def generate_batch(self, batch_size: int) -> torch.Tensor:
        values = torch.rand(
            (batch_size, self.config.n_instances, self.config.n_features),
            device=self.W.device,
        )
        mask = torch.rand_like(values) <= self.feature_probability
        return torch.where(mask, values, torch.zeros((), device=self.W.device))

    def instance_loss(
        self,
        inputs: torch.Tensor,
        outputs: torch.Tensor,
        abs_target: Optional[bool] = None,
    ) -> torch.Tensor:
        if abs_target is None:
            abs_target = self.abs_target
        target = inputs.abs() if abs_target else inputs
        error = self.importance * (target - outputs).square()
        return error.mean(dim=(0, 2))

    @torch.no_grad()
    def evaluate_loss(self, batch_size: int = 4096) -> torch.Tensor:
        was_training = self.training
        self.eval()
        batch = self.generate_batch(batch_size)
        loss = self.instance_loss(batch, self(batch))
        if was_training:
            self.train()
        return loss

    @torch.no_grad()
    def get_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "W": self.W.detach().clone(),
            "b_final": self.b_final.detach().clone(),
        }

    @torch.no_grad()
    def set_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        self.W.copy_(weights["W"].to(self.W.device))
        self.b_final.copy_(weights["b_final"].to(self.b_final.device))


class ReLUHiddenToyModel(ToyModel):
    """Variant with a privileged hidden ReLU basis."""

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(torch.einsum("...if,ifh->...ih", features, self.W))
        return F.relu(torch.einsum("...ih,ifh->...if", hidden, self.W) + self.b_final)


class GroupedToyModel(ToyModel):
    """Base class for grouped feature distributions."""

    def __init__(
        self,
        n_feature_sets: int,
        features_per_set: int,
        n_hidden: int,
        n_instances: int,
        feature_probability: Optional[torch.Tensor] = None,
        importance: Optional[torch.Tensor] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        self.n_feature_sets = n_feature_sets
        self.features_per_set = features_per_set
        config = ToyConfig(
            n_features=n_feature_sets * features_per_set,
            n_hidden=n_hidden,
            n_instances=n_instances,
        )
        super().__init__(
            config,
            feature_probability=feature_probability,
            importance=importance,
            relu_output=True,
            device=device,
        )

    @property
    def set_probability(self) -> torch.Tensor:
        return self.feature_probability[:, :1]


class CorrelatedToyModel(GroupedToyModel):
    """Grouped sparse features where all features in an active set can fire."""

    def generate_batch(self, batch_size: int, p: float = 1.0) -> torch.Tensor:
        batch = torch.zeros(
            (batch_size, self.config.n_instances, self.config.n_features),
            device=self.W.device,
        )
        for group in range(self.n_feature_sets):
            set_on = torch.rand(
                (batch_size, self.config.n_instances, 1),
                device=self.W.device,
            ) <= self.set_probability.unsqueeze(0)
            features_on = torch.rand(
                (batch_size, self.config.n_instances, self.features_per_set),
                device=self.W.device,
            ) <= p
            values = torch.rand(
                (batch_size, self.config.n_instances, self.features_per_set),
                device=self.W.device,
            )
            start = group * self.features_per_set
            end = start + self.features_per_set
            batch[:, :, start:end] = set_on * features_on * values
        return batch


class AntiCorrelatedToyModel(GroupedToyModel):
    """Grouped sparse features where one feature per active set fires."""

    def generate_batch(self, batch_size: int) -> torch.Tensor:
        batch = torch.zeros(
            (batch_size, self.config.n_instances, self.config.n_features),
            device=self.W.device,
        )
        for group in range(self.n_feature_sets):
            set_on = torch.rand(
                (batch_size, self.config.n_instances, 1),
                device=self.W.device,
            ) <= self.set_probability.unsqueeze(0)
            active = torch.randint(
                0,
                self.features_per_set,
                (batch_size, self.config.n_instances, 1),
                device=self.W.device,
            )
            values = torch.zeros(
                (batch_size, self.config.n_instances, self.features_per_set),
                device=self.W.device,
            )
            values.scatter_(-1, active, 1.0)
            start = group * self.features_per_set
            end = start + self.features_per_set
            batch[:, :, start:end] = set_on * values
        return batch


class UntiedReLUHiddenToyModel(ToyModel):
    """Untied hidden-ReLU model for the absolute value computation task."""

    def __init__(
        self,
        config: ToyConfig,
        feature_probability: Optional[torch.Tensor] = None,
        importance: Optional[torch.Tensor] = None,
        device: Optional[torch.device | str] = None,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.relu_output = True
        self.abs_target = True
        self.device_value = torch.device(device) if device is not None else default_device()
        self.W1 = nn.Parameter(
            torch.empty(
                (config.n_instances, config.n_features, config.n_hidden),
                device=self.device_value,
            )
        )
        self.W2 = nn.Parameter(
            torch.empty(
                (config.n_instances, config.n_features, config.n_hidden),
                device=self.device_value,
            )
        )
        self.b_final = nn.Parameter(
            torch.zeros((config.n_instances, config.n_features), device=self.device_value)
        )
        self.reset_parameters()
        self.register_buffer(
            "feature_probability",
            _as_instance_feature_tensor(feature_probability, config, self.device_value),
        )
        self.register_buffer(
            "importance",
            _as_instance_feature_tensor(importance, config, self.device_value),
        )

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.W1)
        nn.init.xavier_normal_(self.W2)
        nn.init.zeros_(self.b_final)

    @property
    def W(self) -> torch.Tensor:
        return self.W1

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.relu(torch.einsum("...if,ifh->...ih", features, self.W1))
        return F.relu(torch.einsum("...ih,ifh->...if", hidden, self.W2) + self.b_final)

    def generate_batch(self, batch_size: int) -> torch.Tensor:
        values = 2 * torch.rand(
            (batch_size, self.config.n_instances, self.config.n_features),
            device=self.W1.device,
        ) - 1
        mask = torch.rand_like(values) <= self.feature_probability
        return torch.where(mask, values, torch.zeros((), device=self.W1.device))

    @torch.no_grad()
    def get_weights(self) -> Dict[str, torch.Tensor]:
        return {
            "W1": self.W1.detach().clone(),
            "W2": self.W2.detach().clone(),
            "b_final": self.b_final.detach().clone(),
        }

    @torch.no_grad()
    def set_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        self.W1.copy_(weights["W1"].to(self.W1.device))
        self.W2.copy_(weights["W2"].to(self.W2.device))
        self.b_final.copy_(weights["b_final"].to(self.b_final.device))


def model_device(model: nn.Module) -> torch.device:
    return next(model.parameters()).device


def _lr_scale(name: str) -> Callable[[int, int], float]:
    if name == "constant":
        return lambda _step, _steps: 1.0
    if name == "linear":
        return lambda step, steps: 1.0 - step / max(steps, 1)
    if name == "cosine":
        return lambda step, steps: float(np.cos(0.5 * np.pi * step / max(steps - 1, 1)))
    raise ValueError(f"Unknown lr schedule: {name}")


def train_model(
    model: ToyModel,
    steps: int = 10_000,
    batch_size: int = 1024,
    lr: float = 1e-3,
    lr_schedule: str = "constant",
    weight_decay: float = 1e-2,
    progress: bool = True,
) -> torch.Tensor:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scale_fn = _lr_scale(lr_schedule)
    losses = []

    iterator = tqdm(range(steps), disable=not progress)
    model.train()
    for step in iterator:
        step_lr = lr * scale_fn(step, steps)
        for group in optimizer.param_groups:
            group["lr"] = step_lr

        batch = model.generate_batch(batch_size)
        outputs = model(batch)
        instance_losses = model.instance_loss(batch, outputs)
        loss = instance_losses.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        losses.append(instance_losses.detach().cpu())
        if progress and (step % 50 == 0 or step + 1 == steps):
            iterator.set_postfix(loss=float(loss.detach().cpu()), lr=step_lr)

    model.eval()
    return torch.stack(losses)


def train_trials(
    model: ToyModel,
    trials: int,
    steps: int,
    batch_size: int = 1024,
    lr: float = 1e-3,
    lr_schedule: str = "constant",
    weight_decay: float = 1e-2,
    test_batch_size: int = 4096,
    seed: Optional[int] = None,
    progress: bool = True,
) -> torch.Tensor:
    best_losses = torch.full(
        (model.config.n_instances,),
        float("inf"),
        device=model_device(model),
    )
    best_weights = model.get_weights()

    iterator = tqdm(range(trials), disable=not progress, desc="trials")
    for trial in iterator:
        if seed is not None:
            set_seed(seed + trial)
        model.reset_parameters()
        train_model(
            model,
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            lr_schedule=lr_schedule,
            weight_decay=weight_decay,
            progress=False,
        )

        losses = model.evaluate_loss(test_batch_size)
        current = model.get_weights()
        better = losses < best_losses
        for name, value in current.items():
            mask = better.reshape(-1, *([1] * (value.ndim - 1)))
            best_weights[name] = torch.where(mask, value, best_weights[name])
        best_losses = torch.where(better, losses.detach(), best_losses)
        if progress:
            iterator.set_postfix(best=float(best_losses.mean().detach().cpu()))

    model.set_weights(best_weights)
    model.eval()
    return best_losses.detach().cpu()


def train_with_checkpoints(
    model: ToyModel,
    checkpoints: Iterable[int],
    batch_size: int = 1024,
    lr: float = 1e-3,
    lr_schedule: str = "constant",
    weight_decay: float = 1e-2,
    test_batch_size: int = 4096,
    progress: bool = True,
) -> tuple[list[Dict[str, torch.Tensor]], torch.Tensor]:
    checkpoints = sorted({int(c) for c in checkpoints})
    if not checkpoints:
        return [], torch.empty((0, model.config.n_instances))

    max_step = max(checkpoints)
    checkpoint_set = set(checkpoints)
    weights = []
    losses = []

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scale_fn = _lr_scale(lr_schedule)

    def save_checkpoint() -> None:
        weights.append(model.get_weights())
        losses.append(model.evaluate_loss(test_batch_size).detach().cpu())

    if 0 in checkpoint_set:
        save_checkpoint()

    iterator = tqdm(range(1, max_step + 1), disable=not progress, desc="checkpoints")
    model.train()
    for step in iterator:
        step_lr = lr * scale_fn(step - 1, max_step)
        for group in optimizer.param_groups:
            group["lr"] = step_lr

        batch = model.generate_batch(batch_size)
        outputs = model(batch)
        instance_losses = model.instance_loss(batch, outputs)
        loss = instance_losses.mean()

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        if step in checkpoint_set:
            save_checkpoint()
            if progress:
                iterator.set_postfix(loss=float(loss.detach().cpu()), lr=step_lr)

    model.eval()
    return weights, torch.stack(losses) if losses else torch.empty((0, model.config.n_instances))
