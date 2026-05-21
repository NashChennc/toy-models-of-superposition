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


def canonicalize_2d(W: torch.Tensor, feature_index: int = 0) -> torch.Tensor:
    angle = torch.atan2(W[feature_index, 1], W[feature_index, 0])
    rotation_angle = angle - torch.tensor(np.pi / 2, dtype=W.dtype, device=W.device)
    rotation = torch.stack(
        [
            torch.stack([torch.cos(rotation_angle), -torch.sin(rotation_angle)]),
            torch.stack([torch.sin(rotation_angle), torch.cos(rotation_angle)]),
        ]
    )
    return W @ rotation


def save_2d_feature_vectors(
    Ws: torch.Tensor,
    relative_density: torch.Tensor,
    path: str | Path,
    title: str = "2D feature vectors",
) -> Path:
    path = _prepare_path(path)
    Ws = Ws.detach().cpu()
    relative_density = relative_density.detach().cpu()

    fig, ax = plt.subplots(figsize=(5, 5), dpi=160)
    cmap = plt.get_cmap("viridis")
    norm = mcolors.LogNorm(vmin=max(float(relative_density.min()), 1e-6), vmax=float(relative_density.max()))

    for index, W in enumerate(Ws):
        feature_index = 0 if torch.linalg.norm(W[0]) > 0.5 else min(1, W.shape[0] - 1)
        W_rot = canonicalize_2d(W, feature_index=feature_index)
        color = cmap(norm(float(relative_density[index])))
        for row in W_rot:
            ax.plot([0, row[0]], [0, row[1]], color=color, lw=0.7)
            ax.scatter(row[0], row[1], color=color, s=10)

    theta = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), color="black", lw=0.5)
    ax.set_aspect("equal")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("relative feature density")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_nonuniform_loss_scatter(
    relative_density: torch.Tensor,
    losses_by_trial: list[torch.Tensor],
    represented_by_trial: list[torch.Tensor],
    path: str | Path,
) -> Path:
    path = _prepare_path(path)
    fig, ax = plt.subplots(figsize=(7, 4), dpi=160)
    colors = {3: "green", 4: "gold", 5: "darkorange"}
    x = relative_density.detach().cpu().numpy()
    for losses, represented in zip(losses_by_trial, represented_by_trial):
        y = losses.detach().cpu().numpy()
        c = [colors.get(int(v), "darkorange") for v in represented.detach().cpu()]
        ax.scatter(x, y, c=c, s=14, alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("relative feature density")
    ax.set_ylabel("test loss")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_grouped_features_row(
    Ws: torch.Tensor,
    n_feature_sets: int,
    features_per_set: int,
    path: str | Path,
    titles: Optional[list[str]] = None,
) -> Path:
    path = _prepare_path(path)
    Ws = Ws.detach().cpu()
    n_cols = len(Ws)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.0 * n_cols, 3.0), dpi=160)
    if n_cols == 1:
        axes = [axes]
    colors = plt.get_cmap("tab10")
    for col, (ax, W) in enumerate(zip(axes, Ws)):
        for feature in range(W.shape[0]):
            group = feature // features_per_set
            color = colors(group % 10)
            ax.plot([0, W[feature, 0]], [0, W[feature, 1]], color=color, lw=1.0)
            ax.scatter(W[feature, 0], W[feature, 1], color=color, s=20)
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if titles:
            ax.set_title(titles[col])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_dimensionality_over_time(
    checkpoints: torch.Tensor,
    dimensionalities: torch.Tensor,
    losses: torch.Tensor,
    path: str | Path,
) -> Path:
    path = _prepare_path(path)
    checkpoints = checkpoints.detach().cpu().numpy()
    dimensionalities = dimensionalities.detach().cpu().numpy()
    losses = losses.detach().cpu().numpy()

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(7, 6),
        dpi=160,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    for feature in range(dimensionalities.shape[1]):
        axes[0].plot(checkpoints, dimensionalities[:, feature], color="black", alpha=0.25, lw=0.8)
    axes[0].set_xscale("log")
    axes[0].set_ylabel("feature dimensionality")

    axes[1].plot(checkpoints, losses, color="black", lw=1)
    axes[1].set_xscale("log")
    axes[1].set_ylabel("loss")
    axes[1].set_xlabel("training step")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_3d_geometry(
    checkpoints: torch.Tensor,
    weights: torch.Tensor,
    losses: torch.Tensor,
    path: str | Path,
    iteration_indices: Optional[list[int]] = None,
) -> Path:
    path = _prepare_path(path)
    checkpoints_np = checkpoints.detach().cpu().numpy()
    weights_np = weights.detach().cpu().numpy()
    losses_np = losses.detach().cpu().numpy()
    if iteration_indices is None:
        iteration_indices = [min(4, len(checkpoints_np) - 1), len(checkpoints_np) // 2, len(checkpoints_np) - 1]

    fig = plt.figure(figsize=(4 * len(iteration_indices), 6), dpi=160)
    colors = plt.get_cmap("tab10")
    for col, limit in enumerate(iteration_indices):
        ax = fig.add_subplot(2, len(iteration_indices), col + 1, projection="3d")
        limit = max(1, min(limit, len(checkpoints_np) - 1))
        for feature in range(weights_np.shape[1]):
            ax.plot3D(
                weights_np[: limit + 1, feature, 0],
                weights_np[: limit + 1, feature, 1],
                weights_np[: limit + 1, feature, 2],
                color=colors(feature % 10),
                lw=1,
            )
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_title(f"step {int(checkpoints_np[limit])}")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])

    ax_loss = fig.add_subplot(2, 1, 2)
    ax_loss.plot(checkpoints_np, losses_np, color="black")
    for limit in iteration_indices:
        ax_loss.axvline(checkpoints_np[max(0, min(limit, len(checkpoints_np) - 1))], color="0.4", ls="--", lw=0.8)
    ax_loss.set_xscale("log")
    ax_loss.set_yscale("log")
    ax_loss.set_xlabel("training step")
    ax_loss.set_ylabel("loss")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_adversarial_plots(
    x_values: torch.Tensor,
    vulnerability: torch.Tensor,
    features_per_dim: torch.Tensor,
    path: str | Path,
) -> Path:
    path = _prepare_path(path)
    x = x_values.detach().cpu().numpy()
    vulnerability_np = vulnerability.detach().cpu().numpy()
    features_np = features_per_dim.detach().cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), dpi=160)
    axes[0].plot(x, vulnerability_np, color="black")
    axes[0].set_xscale("log")
    axes[0].set_ylabel("adversarial vulnerability")
    axes[0].set_xlabel("1 / feature density")

    axes[1].plot(x, features_np, color="black")
    axes[1].set_xscale("log")
    axes[1].set_ylabel("features per dimension")
    axes[1].set_xlabel("1 / feature density")

    axes[2].plot(features_np, vulnerability_np, color="black")
    axes[2].scatter(features_np, vulnerability_np, color="black", s=12)
    axes[2].set_xlabel("features per dimension")
    axes[2].set_ylabel("adversarial vulnerability")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_matrix_row(
    matrices: torch.Tensor,
    path: str | Path,
    titles: Optional[list[str]] = None,
    cmap: str = "coolwarm",
) -> Path:
    path = _prepare_path(path)
    matrices = matrices.detach().cpu()
    n_cols = len(matrices)
    fig, axes = plt.subplots(1, n_cols, figsize=(3 * n_cols, 3), dpi=160)
    if n_cols == 1:
        axes = [axes]
    vmax = float(torch.clamp(matrices.abs().max(), min=1e-6))
    for i, ax in enumerate(axes):
        ax.imshow(matrices[i], cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        if titles:
            ax.set_title(titles[i])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_stacked_neuron_bars(
    matrices: list[torch.Tensor],
    path: str | Path,
    titles: Optional[list[str]] = None,
    normalize: bool = False,
) -> Path:
    path = _prepare_path(path)
    n_cols = len(matrices)
    fig, axes = plt.subplots(1, n_cols, figsize=(4 * n_cols, 3), dpi=160)
    if n_cols == 1:
        axes = [axes]
    colors = plt.get_cmap("tab20")
    for col, (ax, matrix) in enumerate(zip(axes, matrices)):
        W = matrix.detach().cpu()
        if normalize:
            W = W / torch.clamp(torch.linalg.norm(W, dim=1, keepdim=True), min=1e-6)
        positive_bottom = torch.zeros(W.shape[1])
        negative_bottom = torch.zeros(W.shape[1])
        for feature in range(W.shape[0]):
            values = W[feature]
            color = colors(feature % 20)
            pos = torch.clamp(values, min=0)
            neg = torch.clamp(values, max=0)
            ax.bar(torch.arange(W.shape[1]), pos, bottom=positive_bottom, color=color, width=0.85)
            ax.bar(torch.arange(W.shape[1]), neg, bottom=negative_bottom, color=color, width=0.85)
            positive_bottom += pos
            negative_bottom += neg
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        if titles:
            ax.set_title(titles[col])
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path
