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
from tms_repro.metrics import gram_matrix, norm_and_superposition
from tms_repro.model import ToyConfig, ToyModel, default_device, set_seed
from tms_repro.plotting import save_matrix_row


def train_l1(
    model: ToyModel,
    l1_lambda: float,
    steps: int,
    batch_size: int,
    lr: float,
    progress: bool,
) -> torch.Tensor:
    from tqdm.auto import tqdm

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    losses = []
    iterator = tqdm(range(steps), disable=not progress)
    for step in iterator:
        batch = model.generate_batch(batch_size)
        hidden = torch.einsum("...if,ifh->...ih", batch, model.W)
        outputs = model(batch)
        instance_losses = model.instance_loss(batch, outputs)
        penalty = hidden.abs().mean()
        loss = instance_losses.mean() + l1_lambda * penalty
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(instance_losses.detach().cpu())
        if progress and (step % 50 == 0 or step + 1 == steps):
            iterator.set_postfix(loss=float(instance_losses.mean().detach().cpu()), l1=l1_lambda)
    return torch.stack(losses)


def run(output_dir: str | Path, quick: bool = False, seed: int = 50, progress: bool = True) -> dict:
    set_seed(seed)
    output_dir = ensure_dir(Path(output_dir) / "regularization")
    if quick:
        cfg = ToyConfig(n_features=30, n_hidden=6, n_instances=8)
        lambdas = torch.tensor([0.0, 1e-3, 1e-2])
        steps = 350
        batch_size = 256
    else:
        cfg = ToyConfig(n_features=80, n_hidden=20, n_instances=12)
        lambdas = torch.tensor([0.0, 1e-5, 1e-4, 1e-3, 1e-2])
        steps = 5_000
        batch_size = 1024
    density = 20 ** -torch.linspace(0, 1, cfg.n_instances)
    importance = 0.9 ** torch.arange(cfg.n_features)

    summaries = []
    grams = []
    for index, l1_lambda in enumerate(lambdas):
        set_seed(seed + index)
        model = ToyModel(
            cfg,
            feature_probability=density[:, None],
            importance=importance,
            device=default_device(),
        )
        losses = train_l1(
            model,
            float(l1_lambda),
            steps=steps,
            batch_size=batch_size,
            lr=1e-3,
            progress=progress,
        )
        norms, superposition = norm_and_superposition(model.W.detach().cpu())
        summaries.append(
            {
                "lambda": float(l1_lambda),
                "loss_mean": float(losses[-1].mean()),
                "learned_features": float((norms > 0.2).float().mean()),
                "mean_superposition": float(superposition.mean()),
                "mean_norm": float(norms.mean()),
            }
        )
        middle = cfg.n_instances // 2
        grams.append(gram_matrix(model.W.detach().cpu())[middle])

    summary_path = output_dir / "l1_regularization_summary.png"
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), dpi=160)
    xs = np.array([item["lambda"] for item in summaries])
    for ax, key, ylabel in [
        (axes[0], "loss_mean", "loss"),
        (axes[1], "learned_features", "learned fraction"),
        (axes[2], "mean_superposition", "mean superposition"),
    ]:
        ax.plot(xs + 1e-12, [item[key] for item in summaries], marker="o", color="black")
        ax.set_xscale("log")
        ax.set_xlabel("L1 activation penalty")
        ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(summary_path, bbox_inches="tight")
    plt.close(fig)

    weights_path = save_matrix_row(
        torch.stack(grams),
        output_dir / "l1_regularization_weights.png",
        titles=[f"lambda={float(x):.0e}" for x in lambdas],
    )
    np.savez(
        output_dir / "regularization.npz",
        lambdas=lambdas.numpy(),
        summaries=np.array([[item["loss_mean"], item["learned_features"], item["mean_superposition"]] for item in summaries]),
    )
    results = {
        "quick": quick,
        "seed": seed,
        "config": cfg.to_dict(),
        "steps": steps,
        "summaries": summaries,
        "summary_figure": summary_path,
        "weights_figure": weights_path,
    }
    save_json(results, output_dir / "metrics.json")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    run(args.output_dir, quick=args.quick, seed=args.seed, progress=not args.no_progress)


if __name__ == "__main__":
    main()
