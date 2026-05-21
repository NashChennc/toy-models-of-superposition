from __future__ import annotations

import argparse
from pathlib import Path

from tms_repro.mpl import setup_matplotlib_cache

setup_matplotlib_cache()

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np

from tms_repro.io import ensure_dir, save_json


def compressed_sensing_bound(n_features: int, density: np.ndarray, constant: float = 1.0) -> np.ndarray:
    density = np.clip(density, 1e-9, 1.0)
    return constant * (-n_features * density * np.log(density))


def run(output_dir: str | Path, quick: bool = False, seed: int = 60, progress: bool = True) -> dict:
    _ = seed, progress
    output_dir = ensure_dir(Path(output_dir) / "compressed_sensing_bounds")
    n_features = 200 if quick else 10_000
    densities = np.logspace(-4, 0, 200 if quick else 600)
    m_bound = compressed_sensing_bound(n_features, densities)
    features_per_dimension = n_features / np.maximum(m_bound, 1e-9)
    active_features = n_features * densities

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), dpi=160)
    axes[0].plot(densities, m_bound, color="black")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("feature density")
    axes[0].set_ylabel("m bound scale")

    axes[1].plot(densities, features_per_dimension, color="black")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("feature density")
    axes[1].set_ylabel("n / m_bound")

    axes[2].plot(active_features, m_bound, color="black")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("expected active features")
    axes[2].set_ylabel("m bound scale")
    fig.tight_layout()
    figure = output_dir / "compressed_sensing_bounds.png"
    fig.savefig(figure, bbox_inches="tight")
    plt.close(fig)

    np.savez(
        output_dir / "compressed_sensing_bounds.npz",
        densities=densities,
        m_bound=m_bound,
        features_per_dimension=features_per_dimension,
        active_features=active_features,
    )
    results = {
        "quick": quick,
        "n_features": n_features,
        "density_min": float(densities.min()),
        "density_max": float(densities.max()),
        "figure": figure,
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=60)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
