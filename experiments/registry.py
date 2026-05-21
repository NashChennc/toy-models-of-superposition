from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable

from . import (
    compressed_sensing_bounds,
    phase_theory,
    polytope_geometry,
    regularization,
    run_core,
    run_remaining,
)


Runner = Callable[..., dict]


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    section: str
    title: str
    runner: Runner
    outputs: tuple[str, ...]
    tags: tuple[str, ...] = field(default_factory=tuple)
    paper_notes: str = ""

    def config(self, quick: bool) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "section": self.section,
            "quick": quick,
            "outputs": list(self.outputs),
        }


EXPERIMENTS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        "core",
        "core",
        "Core paper figures: demonstrating, phase change, uniform geometry",
        run_core.run,
        (
            "core_metrics.json",
            "demonstrating_superposition/intro_vectors.png",
            "demonstrating_superposition/sparsity_sweep.png",
            "phase_change/phase_change_2f1h.png",
            "phase_change/phase_change_3f2h.png",
            "geometry/feature_dimensionality.png",
        ),
        ("demonstrating", "phase", "geometry"),
    ),
    ExperimentSpec(
        "remaining_empirical",
        "remaining",
        "Remaining empirical sections",
        run_remaining.run,
        (
            "remaining_metrics.json",
            "geometry_variants/nonuniform_2d_features.png",
            "learning_dynamics/dimensionality_over_time.png",
            "adversarial/adversarial_vulnerability.png",
            "privileged_basis/hidden_relu_sparsity_sweep.png",
            "computation/asymmetric_motif_seed5.png",
        ),
        ("geometry", "learning", "adversarial", "privileged_basis", "computation"),
    ),
    ExperimentSpec(
        "phase_theory",
        "phase_theory",
        "Analytic/numerical phase theory and loss surfaces",
        phase_theory.run,
        (
            "phase_theory/phase_theory_loss_surfaces.png",
            "phase_theory/phase_theory_minima.png",
            "phase_theory/phase_theory_vs_empirical.png",
        ),
        ("phase", "theory", "loss_surface"),
    ),
    ExperimentSpec(
        "polytope_geometry",
        "geometry",
        "Polytope labels and feature graph diagnostics",
        polytope_geometry.run,
        (
            "polytope_geometry/polytope_dimensionality.png",
            "polytope_geometry/polytope_feature_graph.png",
            "polytope_geometry/polytope_classifications.csv",
        ),
        ("geometry", "polytope"),
    ),
    ExperimentSpec(
        "regularization",
        "supplement",
        "L1 activation regularization and superposition",
        regularization.run,
        (
            "regularization/l1_regularization_summary.png",
            "regularization/l1_regularization_weights.png",
        ),
        ("regularization", "strategic_picture"),
    ),
    ExperimentSpec(
        "compressed_sensing_bounds",
        "supplement",
        "Compressed-sensing-style bound curves",
        compressed_sensing_bounds.run,
        (
            "compressed_sensing_bounds/compressed_sensing_bounds.png",
        ),
        ("compressed_sensing", "related_work"),
    ),
)


def sections() -> tuple[str, ...]:
    return tuple(sorted({spec.section for spec in EXPERIMENTS}))


def selected_experiments(only: str | None) -> Iterable[ExperimentSpec]:
    if only in (None, "all"):
        return EXPERIMENTS
    matches = [
        spec
        for spec in EXPERIMENTS
        if only == spec.section or only == spec.experiment_id or only in spec.tags
    ]
    if not matches:
        valid = ["all", *sections(), *(spec.experiment_id for spec in EXPERIMENTS)]
        raise ValueError(f"Unknown --only value {only!r}. Valid values include: {', '.join(valid)}")
    return tuple(matches)
