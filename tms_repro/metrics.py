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
