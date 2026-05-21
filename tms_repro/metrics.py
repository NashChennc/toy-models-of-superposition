from __future__ import annotations

import torch


def norm_and_superposition(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return feature vector norms and squared interference per feature.

    W may be shape (n_features, n_hidden) or
    (n_instances, n_features, n_hidden).
    """
    norms = torch.linalg.norm(W, ord=2, dim=-1)
    W_unit = W / torch.clamp(norms.unsqueeze(-1), min=1e-6)

    interference = torch.einsum("...fh,...gh->...fg", W_unit, W)
    n_features = W.shape[-2]
    diagonal = torch.arange(n_features, device=W.device)
    interference[..., diagonal, diagonal] = 0
    superposition = interference.square().sum(dim=-1)
    return norms, superposition


def feature_dimensionality(W: torch.Tensor) -> torch.Tensor:
    """Feature dimensionality from the paper's geometry section."""
    norms = torch.linalg.norm(W, ord=2, dim=-1)
    W_unit = W / torch.clamp(norms.unsqueeze(-1), min=1e-6)
    overlaps = torch.einsum("...fh,...gh->...fg", W_unit, W)
    denominator = overlaps.square().sum(dim=-1)
    return norms.square() / torch.clamp(denominator, min=1e-12)


def gram_matrix(W: torch.Tensor) -> torch.Tensor:
    """Return W W^T for one or more model instances."""
    return torch.einsum("...fh,...gh->...fg", W, W)


def dimensions_per_feature(W: torch.Tensor, n_hidden: int) -> torch.Tensor:
    """The m / ||W||_F^2 aggregate used in uniform superposition plots."""
    fro_sq = W.square().sum(dim=(-2, -1))
    return torch.as_tensor(n_hidden, dtype=W.dtype, device=W.device) / torch.clamp(
        fro_sq, min=1e-12
    )


def features_per_dimension(W: torch.Tensor, n_hidden: int) -> torch.Tensor:
    """The inverse aggregate used in the adversarial robustness section."""
    fro_sq = W.square().sum(dim=(-2, -1))
    return fro_sq / torch.as_tensor(n_hidden, dtype=W.dtype, device=W.device)


@torch.no_grad()
def adversarial_loss(model, attack_scale: float = 0.1) -> torch.Tensor:
    """Worst feature-direction adversarial loss for each instance.

    This follows the paper companion: construct an attack from columns of W W^T
    and measure raw reconstruction loss, not abs-target loss.
    """
    W = model.W.detach()
    WWT = gram_matrix(W)
    worst = torch.zeros(model.config.n_instances, device=W.device)
    for feature in range(model.config.n_features):
        direction = WWT[:, :, feature]
        direction = direction / torch.clamp(torch.linalg.norm(direction, dim=1, keepdim=True), min=1e-6)
        attack = attack_scale * direction
        outputs = model(attack.unsqueeze(0))
        loss = model.instance_loss(WWT[:, :, feature].unsqueeze(0), outputs, abs_target=False)
        worst = torch.maximum(worst, loss.detach())
    return worst.cpu()


@torch.no_grad()
def adversarial_vulnerability(
    baseline_model,
    superposition_model,
    test_batch_size: int = 100_000,
    attack_scale: float = 0.1,
) -> torch.Tensor:
    baseline_adv = adversarial_loss(baseline_model, attack_scale=attack_scale).to(
        baseline_model.W.device
    )
    super_adv = adversarial_loss(superposition_model, attack_scale=attack_scale).to(
        superposition_model.W.device
    )
    batch = baseline_model.generate_batch(test_batch_size)
    baseline_loss = baseline_model.instance_loss(
        batch,
        baseline_model(batch),
        abs_target=False,
    )
    super_loss = superposition_model.instance_loss(
        batch.to(superposition_model.W.device),
        superposition_model(batch.to(superposition_model.W.device)),
        abs_target=False,
    )
    denominator = baseline_adv - baseline_loss.detach()
    denominator = torch.where(
        denominator.abs() < 1e-8,
        torch.where(denominator < 0, -torch.ones_like(denominator), torch.ones_like(denominator))
        * 1e-8,
        denominator,
    )
    return ((super_adv - super_loss.detach()) / denominator).detach().cpu()
