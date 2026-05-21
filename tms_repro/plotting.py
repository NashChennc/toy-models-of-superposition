from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import os
import tempfile

_cache_root = Path(tempfile.gettempdir())
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib-cache"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg-cache"))
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import collections as mc
from matplotlib import colors as mcolors

from .metrics import dimensions_per_feature, feature_dimensionality, gram_matrix, norm_and_superposition
from .model import ToyModel


def _prepare_path(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_intro_diagram(model: ToyModel, path: str | Path) -> Path:
    path = _prepare_path(path)
    W_all = model.W.detach().cpu()
    importance = model.importance[0].detach().cpu().numpy()
    colors = [mcolors.to_rgba(c) for c in plt.cm.viridis(importance)]

    n_instances = model.config.n_instances
    fig, axes = plt.subplots(1, n_instances, figsize=(2.0 * n_instances, 2.1), dpi=160)
    if n_instances == 1:
        axes = [axes]

    for index, ax in enumerate(axes):
        W = W_all[index].numpy()
        ax.scatter(W[:, 0], W[:, 1], c=colors[: W.shape[0]], s=18, zorder=3)
        ax.add_collection(mc.LineCollection(np.stack((np.zeros_like(W), W), axis=1), colors=colors))
        ax.set_aspect("equal")
        ax.set_facecolor("#FCFBF8")
        ax.set_xlim((-1.5, 1.5))
        ax.set_ylim((-1.5, 1.5))
        ax.tick_params(left=False, labelleft=False, bottom=False, labelbottom=False)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["bottom", "left"]:
            ax.spines[spine].set_position("center")

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_feature_sweep(
    model: ToyModel,
    path: str | Path,
    which: Optional[Iterable[int]] = None,
) -> Path:
    path = _prepare_path(path)
    W = model.W.detach().cpu()
    norms, superposition = norm_and_superposition(W)
    weights = gram_matrix(W)

    if which is None:
        which = range(model.config.n_instances)
    which = list(which)

    fig, axes = plt.subplots(
        len(which),
        2,
        figsize=(8, max(2, 1.35 * len(which))),
        dpi=160,
        gridspec_kw={"width_ratios": [1.3, 1]},
    )
    if len(which) == 1:
        axes = np.array([axes])

    cmap = plt.get_cmap("viridis")
    heat_cmap = plt.get_cmap("coolwarm")
    x = np.arange(model.config.n_features)

    for row, instance in enumerate(which):
        ax_bar, ax_heat = axes[row]
        color_values = torch.clamp(superposition[instance], 0, 1).numpy()
        ax_bar.bar(x, norms[instance].numpy(), color=cmap(color_values), width=0.85)
        if model.config.n_hidden < model.config.n_features:
            ax_bar.axvline(model.config.n_hidden - 0.5, color="black", lw=0.5, alpha=0.5)
        ax_bar.set_ylim(0, max(1.05, float(norms[instance].max()) * 1.05))
        ax_bar.set_ylabel(f"inst {instance}", rotation=0, ha="right", va="center")
        ax_bar.tick_params(axis="both", labelsize=7)

        data = weights[instance].numpy()
        ax_heat.imshow(data, cmap=heat_cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax_heat.tick_params(axis="both", labelsize=7)

    axes[0, 0].set_title("feature norm")
    axes[0, 1].set_title("W W^T")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def phase_colors(norm_grid: np.ndarray, superposition_grid: np.ndarray) -> np.ndarray:
    x = np.clip(norm_grid[..., None], 0, 1)
    y = np.clip(superposition_grid[..., None], 0, 1)

    bottom_left = np.array([1.0, 1.0, 1.0])
    bottom_right = np.array([1.0, 1.0, 1.0])
    top_left = np.array([0.0, 0.0, 1.0])
    top_right = np.array([1.0, 0.0, 0.0])
    colors = (1 - x) * ((1 - y) * bottom_left + y * bottom_right) + x * (
        (1 - y) * top_left + y * top_right
    )
    return np.clip(colors, 0, 1)


def save_phase_diagram(
    norm_grid: np.ndarray,
    superposition_grid: np.ndarray,
    densities: np.ndarray,
    relative_importances: np.ndarray,
    path: str | Path,
    title: str,
) -> Path:
    path = _prepare_path(path)
    colors = phase_colors(norm_grid, superposition_grid)

    fig, ax = plt.subplots(figsize=(6, 5.5), dpi=160)
    ax.imshow(np.transpose(colors, (1, 0, 2)), origin="lower", aspect="auto")

    ticks = np.linspace(0, len(relative_importances) - 1, min(5, len(relative_importances)))
    tick_idx = np.round(ticks).astype(int)
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([f"{relative_importances[i]:.2g}" for i in tick_idx])

    y_ticks = np.linspace(0, len(densities) - 1, min(5, len(densities)))
    y_idx = np.round(y_ticks).astype(int)
    ax.set_yticks(y_idx)
    ax.set_yticklabels([f"{densities[i]:.2g}" for i in y_idx])

    ax.set_xlabel("relative feature importance")
    ax.set_ylabel("feature density")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_dimensionality_plot(
    model: ToyModel,
    path: str | Path,
    scatter: bool = True,
) -> Path:
    path = _prepare_path(path)
    W = model.W.detach().cpu()
    density = model.feature_probability[:, 0].detach().cpu()
    x = 1.0 / density
    aggregate = dimensions_per_feature(W, model.config.n_hidden)
    dims = feature_dimensionality(W)

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=160)
    ax.plot(x.numpy(), aggregate.numpy(), color="0.35", lw=1.2, label="m / ||W||_F^2")
    if scatter:
        rng = np.random.default_rng(0)
        for i in range(model.config.n_instances):
            jitter = np.exp(rng.normal(0, 0.015, model.config.n_features))
            ax.scatter(
                (x[i].item() * jitter),
                dims[i].numpy(),
                s=2,
                color="black",
                alpha=0.45,
                linewidths=0,
            )

    for value in [1.0, 0.5, 1 / 3, 0.25, 0.2]:
        ax.axhline(value, color="0.7", lw=0.5, ls="--", zorder=0)

    ax.set_xscale("log")
    y_max = max(1.05, float(max(aggregate.max(), dims.max())) * 1.05)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("1 / feature density")
    ax.set_ylabel("dimensions per feature")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
