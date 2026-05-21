from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.model import (
    ToyConfig,
    UntiedReLUHiddenToyModel,
    default_device,
    set_seed,
    train_model,
)
from tms_repro.plotting import save_stacked_neuron_bars


def _train_abs_model(
    cfg: ToyConfig,
    density: torch.Tensor,
    importance: torch.Tensor,
    steps: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    progress: bool,
) -> tuple[UntiedReLUHiddenToyModel, torch.Tensor]:
    set_seed(seed)
    model = UntiedReLUHiddenToyModel(
        cfg,
        feature_probability=density,
        importance=importance,
        device=default_device(),
    )
    losses = train_model(
        model,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        progress=progress,
    )
    return model, losses


def run(output_dir: str | Path, quick: bool = False, seed: int = 7, progress: bool = True) -> dict:
    output_dir = ensure_dir(Path(output_dir) / "computation")

    small_cfg = ToyConfig(n_features=3, n_hidden=6, n_instances=1)
    small_steps = 350 if quick else 2_000
    small_model, small_losses = _train_abs_model(
        small_cfg,
        torch.tensor([1.0]),
        torch.pow(0.7, torch.arange(small_cfg.n_features)),
        small_steps,
        256 if quick else 1024,
        1e-3,
        1e-2,
        seed,
        progress,
    )
    small_fig = save_stacked_neuron_bars(
        [small_model.W1.detach()[0], small_model.W2.detach()[0]],
        output_dir / "small_abs_w1_w2.png",
        titles=["W1", "W2"],
    )

    if quick:
        large_cfg = ToyConfig(n_features=24, n_hidden=10, n_instances=5)
        large_density = 1 - torch.tensor([0.0, 0.7, 0.9, 0.97, 0.99])
        large_steps = 350
        large_batch = 256
    else:
        large_cfg = ToyConfig(n_features=100, n_hidden=40, n_instances=7)
        large_density = 1 - torch.tensor([0.0, 0.7, 0.9, 0.97, 0.99, 0.997, 0.999])
        large_steps = 2_000
        large_batch = 1024
    large_model, large_losses = _train_abs_model(
        large_cfg,
        large_density,
        torch.pow(0.8, torch.arange(large_cfg.n_features)),
        large_steps,
        large_batch,
        1e-3,
        0.1,
        seed + 1,
        progress,
    )
    selected = sorted({0, large_cfg.n_instances // 2, large_cfg.n_instances - 1})
    large_fig = save_stacked_neuron_bars(
        [large_model.W1.detach()[i] for i in selected],
        output_dir / "large_abs_w1_selected.png",
        titles=[f"d={float(large_density[i]):.3f}" for i in selected],
    )

    motif_cfg = ToyConfig(n_features=6, n_hidden=10, n_instances=1)
    motif_steps = 600 if quick else 5_000
    motif_model, motif_losses = _train_abs_model(
        motif_cfg,
        torch.tensor([0.2]),
        torch.pow(0.7, torch.arange(motif_cfg.n_features)),
        motif_steps,
        128,
        1e-3,
        1e-2,
        5,
        progress,
    )
    motif_fig = save_stacked_neuron_bars(
        [motif_model.W1.detach()[0], motif_model.W2.detach()[0]],
        output_dir / "asymmetric_motif_seed5.png",
        titles=["W1", "W2"],
    )

    np.savez(
        output_dir / "computation.npz",
        small_loss=small_losses[-1].numpy(),
        large_loss=large_losses[-1].numpy(),
        motif_loss=motif_losses[-1].numpy(),
        large_density=large_density.numpy(),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "small_abs": {
            "config": small_cfg.to_dict(),
            "steps": small_steps,
            "loss_mean": float(small_losses[-1].mean()),
            "figure": small_fig,
        },
        "large_abs_sweep": {
            "config": large_cfg.to_dict(),
            "steps": large_steps,
            "loss_mean": float(large_losses[-1].mean()),
            "figure": large_fig,
        },
        "asymmetric_motif": {
            "config": motif_cfg.to_dict(),
            "steps": motif_steps,
            "seed": 5,
            "loss_mean": float(motif_losses[-1].mean()),
            "figure": motif_fig,
        },
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
