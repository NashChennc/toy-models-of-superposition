from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import norm_and_superposition
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_trials
from tms_repro.plotting import save_phase_diagram


CASES = {
    "2f1h": {"n_features": 2, "n_hidden": 1, "paper_trials": 10},
    "3f2h": {"n_features": 3, "n_hidden": 2, "paper_trials": 20},
}


def run_case(
    name: str,
    output_dir: Path,
    quick: bool,
    seed: int,
    progress: bool,
) -> dict:
    case = CASES[name]
    grid_size = 8 if quick else 20
    steps = 300 if quick else 2_000
    trials = 2 if quick else case["paper_trials"]
    batch_size = 256 if quick else 1024

    densities = torch.logspace(-2, 0, grid_size)
    relative_importances = torch.logspace(-1, 1, grid_size)
    feature_probability = densities.repeat(grid_size)[:, None]

    cfg = ToyConfig(
        n_features=case["n_features"],
        n_hidden=case["n_hidden"],
        n_instances=grid_size**2,
    )
    importance = torch.ones((cfg.n_instances, cfg.n_features))
    importance[:, -1] = relative_importances.repeat_interleave(grid_size)

    model = ToyModel(
        cfg,
        feature_probability=feature_probability,
        importance=importance,
        device=default_device(),
    )
    best_losses = train_trials(
        model,
        trials=trials,
        steps=steps,
        batch_size=batch_size,
        lr=1e-2,
        lr_schedule="cosine",
        test_batch_size=2048 if quick else 10_000,
        seed=seed,
        progress=progress,
    )

    norms, superposition = norm_and_superposition(model.W.detach())
    extra_norm = norms[:, -1].reshape(grid_size, grid_size).detach().cpu().numpy()
    extra_super = superposition[:, -1].reshape(grid_size, grid_size).detach().cpu().numpy()

    figure = save_phase_diagram(
        extra_norm,
        extra_super,
        densities.detach().cpu().numpy(),
        relative_importances.detach().cpu().numpy(),
        output_dir / f"phase_change_{name}.png",
        title=f"Phase change: {name}",
    )
    data_path = output_dir / f"phase_change_{name}.npz"
    np.savez(
        data_path,
        extra_feature_norm=extra_norm,
        extra_feature_superposition=extra_super,
        densities=densities.detach().cpu().numpy(),
        relative_importances=relative_importances.detach().cpu().numpy(),
        best_losses=best_losses.numpy(),
    )

    return {
        "case": name,
        "config": cfg.to_dict(),
        "quick": quick,
        "seed": seed,
        "grid_size": grid_size,
        "steps": steps,
        "trials": trials,
        "batch_size": batch_size,
        "best_loss_mean": float(best_losses.mean()),
        "figure": figure,
        "data": data_path,
    }


def run(
    output_dir: str | Path,
    quick: bool = False,
    case: str = "both",
    seed: int = 1,
    progress: bool = True,
) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "phase_change")
    names = list(CASES) if case == "both" else [case]
    results = {
        name: run_case(name, output_dir, quick=quick, seed=seed, progress=progress)
        for name in names
    }
    save_json({"results": results}, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--case", choices=["both", *CASES.keys()], default="both")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(
        args.output_dir,
        quick=args.quick,
        case=args.case,
        seed=args.seed,
        progress=not args.no_progress,
    )


if __name__ == "__main__":
    main()
