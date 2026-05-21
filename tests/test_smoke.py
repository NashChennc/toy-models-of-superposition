import torch

from tms_repro.metrics import adversarial_loss, feature_dimensionality, norm_and_superposition
from tms_repro.model import (
    AntiCorrelatedToyModel,
    CorrelatedToyModel,
    ReLUHiddenToyModel,
    ToyConfig,
    ToyModel,
    UntiedReLUHiddenToyModel,
    train_model,
    train_trials,
    train_with_checkpoints,
)
from tms_repro.polytope import classify_dimensionality


def test_toy_model_train_smoke_cpu():
    cfg = ToyConfig(n_features=4, n_hidden=2, n_instances=3)
    model = ToyModel(
        cfg,
        feature_probability=torch.tensor([1.0, 0.5, 0.25]),
        importance=torch.ones(cfg.n_features),
        device="cpu",
    )
    losses = train_model(model, steps=3, batch_size=8, progress=False)
    assert losses.shape == (3, cfg.n_instances)
    assert torch.isfinite(losses).all()


def test_metrics_shapes():
    W = torch.randn(3, 5, 2)
    norms, superposition = norm_and_superposition(W)
    dims = feature_dimensionality(W)
    assert norms.shape == (3, 5)
    assert superposition.shape == (3, 5)
    assert dims.shape == (3, 5)
    assert torch.isfinite(dims).all()


def test_grouped_generators_shape_cpu():
    corr = CorrelatedToyModel(2, 3, 2, 4, feature_probability=torch.full((4,), 0.2), device="cpu")
    anti = AntiCorrelatedToyModel(2, 3, 2, 4, feature_probability=torch.full((4,), 0.2), device="cpu")
    assert corr.generate_batch(5).shape == (5, 4, 6)
    assert anti.generate_batch(5).shape == (5, 4, 6)


def test_hidden_and_untied_train_smoke_cpu():
    cfg = ToyConfig(n_features=5, n_hidden=3, n_instances=2)
    hidden = ReLUHiddenToyModel(cfg, feature_probability=torch.tensor([0.5, 0.2]), device="cpu")
    losses = train_model(hidden, steps=2, batch_size=8, progress=False)
    assert losses.shape == (2, 2)

    untied = UntiedReLUHiddenToyModel(cfg, feature_probability=torch.tensor([0.5, 0.2]), device="cpu")
    losses = train_trials(untied, trials=1, steps=2, batch_size=8, progress=False)
    assert losses.shape == (2,)
    batch = untied.generate_batch(4)
    assert torch.any(batch < 0)


def test_checkpoints_and_adversarial_smoke_cpu():
    cfg = ToyConfig(n_features=4, n_hidden=2, n_instances=2)
    model = ToyModel(cfg, feature_probability=torch.tensor([0.8, 0.3]), device="cpu")
    weights, losses = train_with_checkpoints(
        model,
        checkpoints=[1, 2],
        batch_size=8,
        test_batch_size=8,
        progress=False,
    )
    assert len(weights) == 2
    assert losses.shape == (2, 2)
    adv = adversarial_loss(model)
    assert adv.shape == (2,)
    assert torch.isfinite(adv).all()


def test_polytope_classifier_known_fractions():
    assert classify_dimensionality(0.50).label == "digon"
    assert classify_dimensionality(2 / 3).label == "triangle"
    assert classify_dimensionality(0.40).label == "pentagon"


def test_registry_has_unique_ids():
    from experiments.registry import EXPERIMENTS

    ids = [spec.experiment_id for spec in EXPERIMENTS]
    assert len(ids) == len(set(ids))
    assert "phase_theory" in ids
