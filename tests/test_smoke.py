import torch

from tms_repro.metrics import feature_dimensionality, norm_and_superposition
from tms_repro.model import ToyConfig, ToyModel, train_model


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
