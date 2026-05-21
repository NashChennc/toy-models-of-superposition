from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import dimensions_per_feature, feature_dimensionality
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_model
from tms_repro.plotting import save_dimensionality_plot, save_feature_sweep


def run(output_dir: str | Path, quick: bool = False, seed: int = 2, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "geometry")
    device = default_device()

    if quick:
        cfg = ToyConfig(n_features=80, n_hidden=10, n_instances=12)
        steps = 700
        batch_size = 256
    else:
        cfg = ToyConfig(n_features=200, n_hidden=20, n_instances=20)
        steps = 10_000
        batch_size = 1024

    model = ToyModel(
        cfg,
        feature_probability=(20 ** -torch.linspace(0, 1, cfg.n_instances))[:, None],
        device=device,
    )
    losses = train_model(
        model,
        steps=steps,
        batch_size=batch_size,
        lr=1e-3,
        lr_schedule="constant",
        progress=progress,
    )

    dim_plot = save_dimensionality_plot(model, output_dir / "feature_dimensionality.png")
    selected = sorted({0, cfg.n_instances // 2, cfg.n_instances - 1})
    weights_plot = save_feature_sweep(model, output_dir / "selected_geometry_weights.png", selected)

    W = model.W.detach().cpu()
    dims = feature_dimensionality(W).numpy()
    aggregate = dimensions_per_feature(W, cfg.n_hidden).numpy()
    density = model.feature_probability[:, 0].detach().cpu().numpy()

    data_path = output_dir / "geometry_dimensionality.npz"
    np.savez(
        data_path,
        feature_dimensionality=dims,
        dimensions_per_feature=aggregate,
        density=density,
        final_loss=losses[-1].numpy(),
    )

    metrics = {
        "device": str(device),
        "quick": quick,
        "seed": seed,
        "config": cfg.to_dict(),
        "steps": steps,
        "batch_size": batch_size,
        "final_loss_mean": float(losses[-1].mean()),
        "dimensionality_mean": float(dims.mean()),
        "figure": dim_plot,
        "weights_figure": weights_plot,
        "data": data_path,
    }
    save_json(metrics, output_dir / "metrics.json")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
