from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import adversarial_vulnerability, features_per_dimension
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_trials
from tms_repro.plotting import save_adversarial_plots


def run(output_dir: str | Path, quick: bool = False, seed: int = 5, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "adversarial")
    device = default_device()

    if quick:
        cfg = ToyConfig(n_features=10, n_hidden=3, n_instances=10)
        steps = 300
        trials = 1
        test_batch_size = 2048
    else:
        cfg = ToyConfig(n_features=20, n_hidden=5, n_instances=40)
        steps = 10_000
        trials = 5
        test_batch_size = 100_000

    density = 1 / torch.linspace(1, 10, cfg.n_instances)
    importance = torch.pow(0.9, torch.arange(cfg.n_features))

    linear_model = ToyModel(
        cfg,
        feature_probability=density,
        importance=importance,
        relu_output=False,
        device=device,
    )
    linear_losses = train_trials(
        linear_model,
        trials=trials,
        steps=steps,
        batch_size=256 if quick else 1024,
        lr=1e-3,
        lr_schedule="constant",
        seed=seed,
        progress=progress,
    )

    relu_model = ToyModel(
        cfg,
        feature_probability=density,
        importance=importance,
        relu_output=True,
        device=device,
    )
    relu_losses = train_trials(
        relu_model,
        trials=trials,
        steps=steps,
        batch_size=256 if quick else 1024,
        lr=1e-3,
        lr_schedule="constant",
        seed=seed + 100,
        progress=progress,
    )

    vulnerability = adversarial_vulnerability(
        linear_model,
        relu_model,
        test_batch_size=test_batch_size,
    )
    per_dim = features_per_dimension(relu_model.W.detach(), cfg.n_hidden).cpu()
    figure = save_adversarial_plots(
        1 / density,
        vulnerability,
        per_dim,
        output_dir / "adversarial_vulnerability.png",
    )
    np.savez(
        output_dir / "adversarial.npz",
        density=density.numpy(),
        vulnerability=vulnerability.numpy(),
        features_per_dimension=per_dim.numpy(),
        linear_losses=linear_losses.numpy(),
        relu_losses=relu_losses.numpy(),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "config": cfg.to_dict(),
        "steps": steps,
        "trials": trials,
        "linear_loss_mean": float(linear_losses.mean()),
        "relu_loss_mean": float(relu_losses.mean()),
        "vulnerability_mean": float(vulnerability.mean()),
        "figure": figure,
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
