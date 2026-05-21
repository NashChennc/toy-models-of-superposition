from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import gram_matrix
from tms_repro.model import ReLUHiddenToyModel, ToyConfig, ToyModel, default_device, set_seed, train_model
from tms_repro.plotting import save_feature_sweep, save_matrix_row, save_stacked_neuron_bars


def run(output_dir: str | Path, quick: bool = False, seed: int = 6, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "privileged_basis")
    device = default_device()

    base_steps = 400 if quick else 5_000
    sweep_steps = 600 if quick else 10_000
    batch_size = 256 if quick else 1024
    cfg = ToyConfig(n_features=10, n_hidden=5, n_instances=3)
    density = 1 - torch.tensor([0.0, 0.7, 0.9])
    importance = torch.pow(0.7, torch.arange(cfg.n_features))

    output_relu = ToyModel(cfg, feature_probability=density, importance=importance, device=device)
    output_losses = train_model(
        output_relu,
        steps=base_steps,
        batch_size=batch_size,
        lr=0.05,
        progress=progress,
    )
    hidden_relu = ReLUHiddenToyModel(
        cfg,
        feature_probability=density,
        importance=importance,
        device=device,
    )
    hidden_losses = train_model(
        hidden_relu,
        steps=base_steps,
        batch_size=batch_size,
        lr=0.05,
        progress=progress,
    )
    output_matrix = save_matrix_row(
        gram_matrix(output_relu.W.detach()),
        output_dir / "output_relu_gram.png",
        titles=[f"d={float(d):.2f}" for d in density],
    )
    hidden_matrix = save_matrix_row(
        gram_matrix(hidden_relu.W.detach()),
        output_dir / "hidden_relu_gram.png",
        titles=[f"d={float(d):.2f}" for d in density],
    )
    hidden_bars = save_stacked_neuron_bars(
        [hidden_relu.W.detach()[i] for i in range(cfg.n_instances)],
        output_dir / "hidden_relu_neuron_bars.png",
        titles=[f"d={float(d):.2f}" for d in density],
    )

    sweep_density = 1 - torch.tensor([0.0, 0.65, 0.85, 0.88, 0.94, 0.99])
    sweep_cfg = ToyConfig(n_features=10, n_hidden=5, n_instances=len(sweep_density))
    sweep_model = ReLUHiddenToyModel(
        sweep_cfg,
        feature_probability=sweep_density,
        importance=importance,
        device=device,
    )
    sweep_losses = train_model(
        sweep_model,
        steps=sweep_steps,
        batch_size=batch_size,
        lr=1e-3,
        progress=progress,
    )
    sweep_fig = save_feature_sweep(
        sweep_model,
        output_dir / "hidden_relu_sparsity_sweep.png",
        which=range(sweep_cfg.n_instances),
    )

    np.savez(
        output_dir / "privileged_basis.npz",
        density=density.numpy(),
        sweep_density=sweep_density.numpy(),
        output_relu_loss=output_losses[-1].numpy(),
        hidden_relu_loss=hidden_losses[-1].numpy(),
        sweep_loss=sweep_losses[-1].numpy(),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "comparison": {
            "config": cfg.to_dict(),
            "steps": base_steps,
            "output_relu_loss_mean": float(output_losses[-1].mean()),
            "hidden_relu_loss_mean": float(hidden_losses[-1].mean()),
            "output_matrix": output_matrix,
            "hidden_matrix": hidden_matrix,
            "hidden_bars": hidden_bars,
        },
        "sweep": {
            "config": sweep_cfg.to_dict(),
            "steps": sweep_steps,
            "loss_mean": float(sweep_losses[-1].mean()),
            "figure": sweep_fig,
        },
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=6)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
