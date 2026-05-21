"""Reproduction utilities for Anthropic's Toy Models of Superposition."""

from .model import (
    AntiCorrelatedToyModel,
    CorrelatedToyModel,
    ReLUHiddenToyModel,
    ToyConfig,
    ToyModel,
    UntiedReLUHiddenToyModel,
    default_device,
    set_seed,
    train_model,
    train_trials,
    train_with_checkpoints,
)
from .polytope import POLYTOPE_FRACTIONS, classify_dimensionality, classify_features

__all__ = [
    "AntiCorrelatedToyModel",
    "CorrelatedToyModel",
    "ReLUHiddenToyModel",
    "ToyConfig",
    "ToyModel",
    "UntiedReLUHiddenToyModel",
    "default_device",
    "set_seed",
    "train_model",
    "train_trials",
    "train_with_checkpoints",
    "POLYTOPE_FRACTIONS",
    "classify_dimensionality",
    "classify_features",
]
