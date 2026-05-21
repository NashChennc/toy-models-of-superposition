from __future__ import annotations

import argparse
from pathlib import Path

import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_model
from tms_repro.plotting import save_feature_sweep, save_intro_diagram


def run(output_dir: str | Path, quick: bool = False, seed: int = 0, progress: bool = True) -> dict:
    set_seed(seed)
    device = default_device()
    output_dir = ensure_dir(Path(output_dir) / "demonstrating_superposition")

    intro_cfg = ToyConfig(n_features=5, n_hidden=2, n_instances=10)
    intro_model = ToyModel(
        intro_cfg,
        importance=(0.9 ** torch.arange(intro_cfg.n_features))[None, :],
        feature_probability=(20 ** -torch.linspace(0, 1, intro_cfg.n_instances))[:, None],
        device=device,
    )
    intro_steps = 500 if quick else 10_000
    intro_batch = 256 if quick else 1024
    intro_losses = train_model(
        intro_model,
        steps=intro_steps,
        batch_size=intro_batch,
        lr=1e-3,
        lr_schedule="constant",
        progress=progress,
    )
    intro_path = save_intro_diagram(intro_model, output_dir / "intro_vectors.png")

    if quick:
        sweep_cfg = ToyConfig(n_features=40, n_hidden=8, n_instances=10)
        sweep_steps = 700
        sweep_batch = 256
    else:
        sweep_cfg = ToyConfig(n_features=100, n_hidden=20, n_instances=20)
        sweep_steps = 10_000
        sweep_batch = 1024

    sweep_model = ToyModel(
        sweep_cfg,
        importance=(100 ** -torch.linspace(0, 1, sweep_cfg.n_features))[None, :],
        feature_probability=(20 ** -torch.linspace(0, 1, sweep_cfg.n_instances))[:, None],
        device=device,
    )
    sweep_losses = train_model(
        sweep_model,
        steps=sweep_steps,
        batch_size=sweep_batch,
        lr=1e-3,
        lr_schedule="constant",
        progress=progress,
    )
    stride = 1 if quick else 2
    sweep_path = save_feature_sweep(
        sweep_model,
        output_dir / "sparsity_sweep.png",
        which=range(0, sweep_cfg.n_instances, stride),
    )

    metrics = {
        "device": str(device),
        "quick": quick,
        "seed": seed,
        "intro": {
            "config": intro_cfg.to_dict(),
            "steps": intro_steps,
            "batch_size": intro_batch,
            "final_loss_mean": float(intro_losses[-1].mean()),
            "figure": intro_path,
        },
        "sparsity_sweep": {
            "config": sweep_cfg.to_dict(),
            "steps": sweep_steps,
            "batch_size": sweep_batch,
            "final_loss_mean": float(sweep_losses[-1].mean()),
            "figure": sweep_path,
        },
    }
    save_json(metrics, output_dir / "metrics.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
