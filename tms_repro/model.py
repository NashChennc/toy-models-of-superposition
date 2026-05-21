from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Dict, Optional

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
        device: Optional[torch.device | str] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.relu_output = relu_output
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

    def instance_loss(self, inputs: torch.Tensor, outputs: torch.Tensor) -> torch.Tensor:
        error = self.importance * (inputs.abs() - outputs).square()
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
    best_losses = torch.full((model.config.n_instances,), float("inf"), device=model.W.device)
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
