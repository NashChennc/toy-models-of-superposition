from __future__ import annotations

import argparse
from pathlib import Path

from tms_repro.mpl import setup_matplotlib_cache

setup_matplotlib_cache()

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import torch

from tms_repro.io import ensure_dir, save_json
from tms_repro.metrics import norm_and_superposition
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed, train_trials


def expected_loss_surface(
    density: float,
    relative_importance: float,
    weight_limit: float = 1.5,
    grid_size: int = 81,
    samples: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.linspace(-weight_limit, weight_limit, grid_size, dtype=np.float64)
    w1, w2 = np.meshgrid(values, values, indexing="xy")
    loss = np.zeros_like(w1)
    xs = (np.arange(samples, dtype=np.float64) + 0.5) / samples
    importance = np.array([1.0, relative_importance], dtype=np.float64)

    states = [
        ((0.0, 0.0), (1 - density) ** 2),
        ((None, 0.0), density * (1 - density)),
        ((0.0, None), density * (1 - density)),
        ((None, None), density**2),
    ]
    for state, probability in states:
        if probability == 0:
            continue
        x1s = xs if state[0] is None else np.array([state[0]])
        x2s = xs if state[1] is None else np.array([state[1]])
        state_loss = np.zeros_like(loss)
        for x1 in x1s:
            for x2 in x2s:
                hidden = w1 * x1 + w2 * x2
                y1 = np.maximum(0.0, w1 * hidden)
                y2 = np.maximum(0.0, w2 * hidden)
                state_loss += importance[0] * (x1 - y1) ** 2 + importance[1] * (x2 - y2) ** 2
        state_loss /= len(x1s) * len(x2s)
        loss += probability * state_loss
    return values, values, loss


def classify_weights(w1: float, w2: float, threshold: float = 0.2) -> str:
    if abs(w2) < threshold:
        return "not_learned"
    if abs(w1) < threshold:
        return "extra_only"
    if np.sign(w1) == np.sign(w2):
        return "confused"
    return "superposition"


def scan_minima(grid_size: int, surface_grid: int, samples: int) -> dict:
    densities = np.logspace(-2, 0, grid_size)
    importances = np.logspace(-1, 1, grid_size)
    min_w = np.zeros((grid_size, grid_size, 2), dtype=np.float64)
    min_loss = np.zeros((grid_size, grid_size), dtype=np.float64)
    labels = np.empty((grid_size, grid_size), dtype=object)
    for i, rel in enumerate(importances):
        for j, density in enumerate(densities):
            w1_values, w2_values, loss = expected_loss_surface(
                float(density),
                float(rel),
                grid_size=surface_grid,
                samples=samples,
            )
            arg = np.unravel_index(np.argmin(loss), loss.shape)
            w1 = w1_values[arg[1]]
            w2 = w2_values[arg[0]]
            min_w[i, j] = [w1, w2]
            min_loss[i, j] = loss[arg]
            labels[i, j] = classify_weights(float(w1), float(w2))
    return {
        "densities": densities,
        "relative_importances": importances,
        "min_w": min_w,
        "min_loss": min_loss,
        "labels": labels,
    }


def _label_to_int(labels: np.ndarray) -> np.ndarray:
    mapping = {"not_learned": 0, "extra_only": 1, "superposition": 2, "confused": 3}
    return np.vectorize(mapping.get)(labels)


def save_loss_surfaces(output_dir: Path, quick: bool) -> Path:
    cases = [(1.0, 0.2), (0.1, 1.0), (0.03, 3.0)]
    grid_size = 51 if quick else 101
    samples = 16 if quick else 40
    fig, axes = plt.subplots(1, len(cases), figsize=(4.2 * len(cases), 3.8), dpi=160)
    for ax, (density, rel) in zip(axes, cases):
        w1, w2, loss = expected_loss_surface(density, rel, grid_size=grid_size, samples=samples)
        ax.contourf(w1, w2, loss, levels=40, cmap="magma")
        arg = np.unravel_index(np.argmin(loss), loss.shape)
        ax.scatter(w1[arg[1]], w2[arg[0]], color="white", edgecolor="black", s=35)
        ax.set_title(f"d={density:.2g}, I2/I1={rel:.2g}")
        ax.set_xlabel("w1")
        ax.set_ylabel("w2")
    fig.tight_layout()
    path = output_dir / "phase_theory_loss_surfaces.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_minima_plot(scan: dict, output_dir: Path) -> Path:
    labels = _label_to_int(scan["labels"])
    colors = np.array(
        [
            [1.0, 1.0, 1.0],
            [0.2, 0.2, 0.9],
            [0.9, 0.1, 0.1],
            [0.55, 0.0, 0.65],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=160)
    ax.imshow(colors[labels].transpose(1, 0, 2), origin="lower", aspect="auto")
    ax.set_xlabel("relative importance")
    ax.set_ylabel("feature density")
    x_ticks = np.linspace(0, len(scan["relative_importances"]) - 1, 4).round().astype(int)
    y_ticks = np.linspace(0, len(scan["densities"]) - 1, 4).round().astype(int)
    ax.set_xticks(x_ticks)
    ax.set_yticks(y_ticks)
    ax.set_xticklabels([f"{scan['relative_importances'][int(i)]:.2g}" for i in x_ticks])
    ax.set_yticklabels([f"{scan['densities'][int(i)]:.2g}" for i in y_ticks])
    path = output_dir / "phase_theory_minima.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def empirical_comparison(scan: dict, output_dir: Path, quick: bool, progress: bool) -> tuple[Path, dict]:
    grid_size = 6 if quick else 10
    steps = 250 if quick else 1_000
    trials = 1 if quick else 3
    densities = torch.tensor(np.logspace(-2, 0, grid_size), dtype=torch.float32)
    relative_importances = torch.tensor(np.logspace(-1, 1, grid_size), dtype=torch.float32)
    cfg = ToyConfig(n_features=2, n_hidden=1, n_instances=grid_size**2)
    feature_probability = densities.repeat(grid_size)[:, None]
    importance = torch.ones((cfg.n_instances, cfg.n_features))
    importance[:, -1] = relative_importances.repeat_interleave(grid_size)
    model = ToyModel(
        cfg,
        feature_probability=feature_probability,
        importance=importance,
        device=default_device(),
    )
    losses = train_trials(
        model,
        trials=trials,
        steps=steps,
        batch_size=256 if quick else 1024,
        lr=1e-2,
        lr_schedule="cosine",
        seed=31,
        progress=progress,
    )
    norms, superposition = norm_and_superposition(model.W.detach())
    extra_norm = norms[:, -1].reshape(grid_size, grid_size).cpu().numpy()
    extra_super = superposition[:, -1].reshape(grid_size, grid_size).cpu().numpy()
    empirical = np.where(extra_norm < 0.2, 0, np.where(extra_super > 0.2, 2, 1))

    theory_small = scan_minima(grid_size, 41 if quick else 61, 12 if quick else 20)
    theory = _label_to_int(theory_small["labels"])
    cmap = np.array(
        [
            [1.0, 1.0, 1.0],
            [0.2, 0.2, 0.9],
            [0.9, 0.1, 0.1],
            [0.55, 0.0, 0.65],
        ]
    )
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), dpi=160)
    axes[0].imshow(cmap[theory].transpose(1, 0, 2), origin="lower", aspect="auto")
    axes[0].set_title("theory scan")
    axes[1].imshow(cmap[empirical].transpose(1, 0, 2), origin="lower", aspect="auto")
    axes[1].set_title("trained models")
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    path = output_dir / "phase_theory_vs_empirical.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path, {"steps": steps, "trials": trials, "loss_mean": float(losses.mean())}


def run(output_dir: str | Path, quick: bool = False, seed: int = 30, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "phase_theory")
    surface_path = save_loss_surfaces(output_dir, quick=quick)
    scan = scan_minima(
        grid_size=8 if quick else 20,
        surface_grid=41 if quick else 81,
        samples=12 if quick else 32,
    )
    minima_path = save_minima_plot(scan, output_dir)
    comparison_path, empirical = empirical_comparison(scan, output_dir, quick=quick, progress=progress)
    np.savez(
        output_dir / "phase_theory.npz",
        densities=scan["densities"],
        relative_importances=scan["relative_importances"],
        min_w=scan["min_w"],
        min_loss=scan["min_loss"],
        labels=scan["labels"].astype(str),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "loss_surfaces": surface_path,
        "minima": minima_path,
        "comparison": comparison_path,
        "empirical": empirical,
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=30)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
