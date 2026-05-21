from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import feature_dimensionality
from tms_repro.model import (
    CorrelatedToyModel,
    ToyConfig,
    ToyModel,
    default_device,
    set_seed,
    train_with_checkpoints,
)
from tms_repro.plotting import save_3d_geometry, save_dimensionality_over_time


def _log_checkpoints(start: int, stop: int, count: int) -> torch.Tensor:
    values = torch.logspace(np.log10(start), np.log10(stop), count).round().long()
    return torch.unique(values)


def run(output_dir: str | Path, quick: bool = False, seed: int = 4, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "learning_dynamics")
    device = default_device()

    if quick:
        cfg = ToyConfig(n_features=30, n_hidden=6, n_instances=1)
        checkpoints = _log_checkpoints(5, 300, 18)
        batch_size = 256
    else:
        cfg = ToyConfig(n_features=100, n_hidden=10, n_instances=1)
        checkpoints = _log_checkpoints(100, 100_000, 100)
        batch_size = 1024

    model = ToyModel(
        cfg,
        feature_probability=torch.tensor([0.45]),
        importance=torch.ones(cfg.n_features),
        device=device,
    )
    with torch.no_grad():
        model.W.mul_(0.1)
    weights, losses = train_with_checkpoints(
        model,
        checkpoints,
        batch_size=batch_size,
        lr=1e-3,
        test_batch_size=1024 if quick else 10_000,
        progress=progress,
    )
    dimensionalities = torch.stack([feature_dimensionality(w["W"][0].cpu()) for w in weights])
    standard_loss = losses[:, 0]
    standard_path = save_dimensionality_over_time(
        checkpoints[: len(standard_loss)],
        dimensionalities,
        standard_loss,
        output_dir / "dimensionality_over_time.png",
    )

    if quick:
        corr_checkpoints = _log_checkpoints(5, 300, 18)
    else:
        corr_checkpoints = _log_checkpoints(1, 10_000, 100)
    corr_model = CorrelatedToyModel(
        2,
        3,
        3,
        1,
        feature_probability=torch.tensor([0.01]),
        importance=torch.ones(6),
        device=device,
    )
    with torch.no_grad():
        corr_model.W.mul_(0.1)
    corr_weights, corr_losses = train_with_checkpoints(
        corr_model,
        corr_checkpoints,
        batch_size=256,
        lr=5e-3,
        lr_schedule="constant",
        test_batch_size=1024 if quick else 10_000,
        progress=progress,
    )
    corr_W = torch.stack([w["W"][0].cpu() for w in corr_weights])
    corr_loss = corr_losses[:, 0]
    trajectory_path = save_3d_geometry(
        corr_checkpoints[: len(corr_loss)],
        corr_W,
        corr_loss,
        output_dir / "correlated_3d_trajectory.png",
    )

    np.savez(
        output_dir / "learning_dynamics.npz",
        checkpoints=checkpoints[: len(standard_loss)].numpy(),
        dimensionalities=dimensionalities.numpy(),
        losses=standard_loss.numpy(),
        correlated_checkpoints=corr_checkpoints[: len(corr_loss)].numpy(),
        correlated_losses=corr_loss.numpy(),
        correlated_weights=corr_W.numpy(),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "standard": {
            "config": cfg.to_dict(),
            "max_checkpoint": int(checkpoints.max()),
            "figure": standard_path,
            "final_loss": float(standard_loss[-1]),
        },
        "correlated_3d": {
            "max_checkpoint": int(corr_checkpoints.max()),
            "figure": trajectory_path,
            "final_loss": float(corr_loss[-1]),
        },
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
