from __future__ import annotations

from dataclasses import dataclass

import torch


POLYTOPE_FRACTIONS = {
    "dedicated": 1.0,
    "tetrahedron": 3 / 4,
    "triangle": 2 / 3,
    "digon": 1 / 2,
    "pentagon": 2 / 5,
    "square_antiprism": 3 / 8,
    "unlearned": 0.0,
}


@dataclass(frozen=True)
class PolytopeLabel:
    label: str
    target_dimensionality: float
    error: float


def classify_dimensionality(value: float, tolerance: float = 0.07) -> PolytopeLabel:
    label, target = min(
        POLYTOPE_FRACTIONS.items(),
        key=lambda item: abs(value - item[1]),
    )
    error = abs(value - target)
    if error > tolerance and value > 0.05:
        return PolytopeLabel("other", float("nan"), error)
    return PolytopeLabel(label, target, error)


def classify_features(
    dimensionality: torch.Tensor,
    norms: torch.Tensor,
    norm_threshold: float = 0.15,
    tolerance: float = 0.07,
) -> list[list[PolytopeLabel]]:
    labels: list[list[PolytopeLabel]] = []
    for instance_dims, instance_norms in zip(dimensionality.detach().cpu(), norms.detach().cpu()):
        instance_labels = []
        for value, norm in zip(instance_dims, instance_norms):
            if float(norm) < norm_threshold:
                instance_labels.append(PolytopeLabel("unlearned", 0.0, float(value)))
            else:
                instance_labels.append(classify_dimensionality(float(value), tolerance=tolerance))
        labels.append(instance_labels)
    return labels


def label_counts(labels: list[list[PolytopeLabel]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for instance in labels:
        for label in instance:
            counts[label.label] = counts.get(label.label, 0) + 1
    return counts
