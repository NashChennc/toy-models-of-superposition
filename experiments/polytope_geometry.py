from __future__ import annotations

import argparse
import csv
from pathlib import Path

from tms_repro.mpl import setup_matplotlib_cache

setup_matplotlib_cache()

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import feature_dimensionality, norm_and_superposition
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_model
from tms_repro.polytope import POLYTOPE_FRACTIONS, classify_features, label_counts


def _save_classification_csv(path: Path, dims: torch.Tensor, norms: torch.Tensor, labels) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["instance", "feature", "norm", "dimensionality", "label", "target", "error"])
        for i, instance in enumerate(labels):
            for j, label in enumerate(instance):
                writer.writerow(
                    [
                        i,
                        j,
                        float(norms[i, j]),
                        float(dims[i, j]),
                        label.label,
                        label.target_dimensionality,
                        label.error,
                    ]
                )


def _save_dimensionality_plot(path: Path, density: torch.Tensor, dims: torch.Tensor, labels) -> Path:
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    colors = {
        "dedicated": "black",
        "tetrahedron": "tab:purple",
        "triangle": "tab:blue",
        "digon": "tab:green",
        "pentagon": "tab:orange",
        "square_antiprism": "tab:red",
        "unlearned": "0.75",
        "other": "0.35",
    }
    x_base = (1 / density).detach().cpu().numpy()
    rng = np.random.default_rng(0)
    for i in range(dims.shape[0]):
        for j in range(dims.shape[1]):
            label = labels[i][j].label
            ax.scatter(
                x_base[i] * np.exp(rng.normal(0, 0.01)),
                float(dims[i, j]),
                s=8,
                color=colors.get(label, "0.35"),
                alpha=0.8,
            )
    for name, value in POLYTOPE_FRACTIONS.items():
        if value > 0:
            ax.axhline(value, color="0.8", lw=0.5, ls="--")
            ax.text(x_base.min(), value + 0.005, name, fontsize=7, color="0.35")
    ax.set_xscale("log")
    ax.set_xlabel("1 / feature density")
    ax.set_ylabel("feature dimensionality")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_feature_graph(path: Path, W: torch.Tensor, labels_for_instance) -> Path:
    W = W.detach().cpu()
    norms = torch.linalg.norm(W, dim=1)
    keep = norms > 0.15
    W = W[keep]
    labels_for_instance = [label for label, keep_item in zip(labels_for_instance, keep) if bool(keep_item)]
    if W.shape[0] == 0:
        W = torch.zeros((1, 2))
    W_centered = W - W.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(W_centered, full_matrices=False)
    coords = W_centered @ vh[: min(2, vh.shape[0])].T
    if coords.shape[1] == 1:
        coords = torch.cat([coords, torch.zeros_like(coords)], dim=1)
    coords = coords.numpy()
    W_unit = W / torch.clamp(torch.linalg.norm(W, dim=1, keepdim=True), min=1e-6)
    similarities = torch.abs(W_unit @ W_unit.T).numpy()

    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if similarities[i, j] > 0.35:
                ax.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    color="0.2",
                    alpha=min(0.9, similarities[i, j]),
                    lw=0.5 + similarities[i, j],
                )
    color_map = {
        "dedicated": "black",
        "tetrahedron": "tab:purple",
        "triangle": "tab:blue",
        "digon": "tab:green",
        "pentagon": "tab:orange",
        "square_antiprism": "tab:red",
        "other": "0.35",
    }
    for i, coord in enumerate(coords):
        ax.scatter(coord[0], coord[1], s=28, color=color_map.get(labels_for_instance[i].label, "0.4"))
    ax.set_title("feature graph projection")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def run(output_dir: str | Path, quick: bool = False, seed: int = 40, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "polytope_geometry")
    if quick:
        cfg = ToyConfig(n_features=80, n_hidden=10, n_instances=12)
        steps = 700
        batch_size = 256
    else:
        cfg = ToyConfig(n_features=200, n_hidden=20, n_instances=20)
        steps = 10_000
        batch_size = 1024
    density = 20 ** -torch.linspace(0, 1, cfg.n_instances)
    model = ToyModel(cfg, feature_probability=density[:, None], device=default_device())
    losses = train_model(
        model,
        steps=steps,
        batch_size=batch_size,
        lr=1e-3,
        lr_schedule="constant",
        progress=progress,
    )
    W = model.W.detach().cpu()
    norms, _ = norm_and_superposition(W)
    dims = feature_dimensionality(W)
    labels = classify_features(dims, norms)

    csv_path = output_dir / "polytope_classifications.csv"
    _save_classification_csv(csv_path, dims, norms, labels)
    dim_path = _save_dimensionality_plot(output_dir / "polytope_dimensionality.png", density, dims, labels)
    graph_instance = min(cfg.n_instances - 1, max(0, cfg.n_instances // 2))
    graph_path = _save_feature_graph(
        output_dir / "polytope_feature_graph.png",
        W[graph_instance],
        labels[graph_instance],
    )
    counts = label_counts(labels)
    results = {
        "quick": quick,
        "seed": seed,
        "config": cfg.to_dict(),
        "steps": steps,
        "loss_mean": float(losses[-1].mean()),
        "label_counts": counts,
        "classification_csv": csv_path,
        "dimensionality_figure": dim_path,
        "feature_graph": graph_path,
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
