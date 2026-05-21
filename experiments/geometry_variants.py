from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import gram_matrix, norm_and_superposition
from tms_repro.model import (
    AntiCorrelatedToyModel,
    CorrelatedToyModel,
    ToyConfig,
    ToyModel,
    default_device,
    set_seed,
    train_model,
    train_trials,
)
from tms_repro.plotting import (
    save_2d_feature_vectors,
    save_grouped_features_row,
    save_matrix_row,
    save_nonuniform_loss_scatter,
)


def _nonuniform(output_dir: Path, quick: bool, progress: bool) -> dict:
    device = default_device()
    n_instances = 11 if quick else 41
    steps = 350 if quick else 2_000
    trials = 1 if quick else 4
    cfg = ToyConfig(n_features=5, n_hidden=2, n_instances=n_instances)
    relative_density = torch.logspace(-3, 1, n_instances)
    feature_probability = 0.05 * torch.ones((n_instances, cfg.n_features))
    feature_probability[:, 0] = 0.05 * relative_density

    model = ToyModel(
        cfg,
        feature_probability=feature_probability,
        importance=torch.ones(cfg.n_features),
        device=device,
    )
    losses = train_trials(
        model,
        trials=trials,
        steps=steps,
        batch_size=256 if quick else 1024,
        lr=1e-3,
        seed=10,
        progress=progress,
    )
    feature_path = save_2d_feature_vectors(
        model.W.detach(),
        relative_density,
        output_dir / "nonuniform_2d_features.png",
        title="Non-uniform superposition",
    )

    scatter_trials = 2 if quick else 10
    scatter_steps = 250 if quick else 1_000
    losses_by_trial = []
    represented_by_trial = []
    for trial in range(scatter_trials):
        set_seed(100 + trial)
        model.reset_parameters()
        trial_losses = train_trials(
            model,
            trials=1,
            steps=scatter_steps,
            batch_size=256 if quick else 1024,
            lr=1e-3,
            seed=100 + trial,
            progress=False,
        )
        norms, _ = norm_and_superposition(model.W.detach())
        represented = (norms > 0.5).sum(dim=1)
        losses_by_trial.append(trial_losses)
        represented_by_trial.append(represented.cpu())
    scatter_path = save_nonuniform_loss_scatter(
        relative_density,
        losses_by_trial,
        represented_by_trial,
        output_dir / "nonuniform_loss_scatter.png",
    )

    np.savez(
        output_dir / "nonuniform.npz",
        relative_density=relative_density.numpy(),
        final_losses=losses.numpy(),
        feature_probability=feature_probability.numpy(),
    )
    return {
        "config": cfg.to_dict(),
        "steps": steps,
        "trials": trials,
        "scatter_trials": scatter_trials,
        "figure": feature_path,
        "scatter": scatter_path,
        "loss_mean": float(losses.mean()),
    }


def _grouped(output_dir: Path, quick: bool, progress: bool) -> dict:
    device = default_device()
    steps = 300 if quick else 2_000
    batch_size = 256 if quick else 1024
    results = {}

    cases = [
        ("correlated_2x2", CorrelatedToyModel, 2, 2, 2, 6, torch.full((6,), 0.05), 1),
        ("anticorrelated_2x2", AntiCorrelatedToyModel, 2, 2, 2, 7, torch.full((7,), 0.05), 3),
        ("correlated_3x2", CorrelatedToyModel, 3, 2, 2, 6, torch.full((6,), 0.05), 3),
    ]

    for name, cls, n_sets, per_set, hidden, n_instances, probs, trials in cases:
        use_trials = 1 if quick else trials
        model = cls(
            n_sets,
            per_set,
            hidden,
            n_instances,
            feature_probability=probs,
            importance=torch.ones(n_sets * per_set),
            device=device,
        )
        losses = train_trials(
            model,
            trials=use_trials,
            steps=steps,
            batch_size=batch_size,
            lr=1e-3,
            seed=20,
            progress=progress,
        )
        fig_path = save_grouped_features_row(
            model.W.detach(),
            n_sets,
            per_set,
            output_dir / f"{name}_features.png",
        )
        results[name] = {
            "steps": steps,
            "trials": use_trials,
            "loss_mean": float(losses.mean()),
            "figure": fig_path,
        }

    many_steps = 300 if quick else 2_000
    many_model = CorrelatedToyModel(
        2,
        10,
        10,
        1,
        feature_probability=torch.tensor([0.01]),
        importance=torch.ones(20),
        device=device,
    )
    many_losses = train_model(
        many_model,
        steps=many_steps,
        batch_size=batch_size,
        lr=1e-3,
        progress=progress,
    )
    many_path = save_matrix_row(
        gram_matrix(many_model.W.detach()),
        output_dir / "correlated_2x10_gram.png",
        titles=["2 sets x 10 features"],
    )
    results["correlated_2x10"] = {
        "steps": many_steps,
        "loss_mean": float(many_losses[-1].mean()),
        "figure": many_path,
    }

    sweep_probs = torch.tensor([0.75, 0.25, 0.15, 0.10, 0.01])
    sweep_steps = 450 if quick else 7_500
    sweep_model = CorrelatedToyModel(
        3,
        2,
        2,
        len(sweep_probs),
        feature_probability=sweep_probs,
        importance=torch.ones(6),
        device=device,
    )
    sweep_losses = train_model(
        sweep_model,
        steps=sweep_steps,
        batch_size=batch_size,
        lr=1e-3,
        progress=progress,
    )
    sweep_path = save_grouped_features_row(
        sweep_model.W.detach(),
        3,
        2,
        output_dir / "correlated_sparsity_sweep.png",
        titles=[f"d={float(p):.2f}" for p in sweep_probs],
    )
    results["correlated_sparsity_sweep"] = {
        "steps": sweep_steps,
        "loss_mean": float(sweep_losses[-1].mean()),
        "figure": sweep_path,
    }
    return results


def run(output_dir: str | Path, quick: bool = False, seed: int = 3, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "geometry_variants")
    results = {
        "quick": quick,
        "seed": seed,
        "nonuniform": _nonuniform(output_dir, quick, progress),
        "grouped": _grouped(output_dir, quick, progress),
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
