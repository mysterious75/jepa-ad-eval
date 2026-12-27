import torch

from src.models.jepa_1d import JEPA1D, jepa_loss, sigreg, variance_hinge, vicreg_covariance


def tiny_model() -> JEPA1D:
    return JEPA1D(
        in_features=3, embed_dim=16, patch_size=2, encoder_depth=1, nhead=2,
        dim_feedforward=32, predictor_depth=1, n_future=2, ema_momentum=0.9,
    )


def test_forward_shapes_match_future_tokens():
    model = tiny_model()
    ctx = torch.randn(2, 8, 3)
    fut = torch.randn(2, 4, 3)
    z_pred, z_target = model(ctx, fut)
    assert z_pred.shape == (2, 2, 16)
    assert z_target.shape == (2, 2, 16)


def test_target_encoder_frozen_and_ema_updates():
    model = tiny_model()
    assert all(not p.requires_grad for p in model.target_encoder.parameters())
    before = [p.detach().clone() for p in model.target_encoder.parameters()]
    online = [p.detach().clone() for p in model.context_encoder.parameters()]
    model.update_target(momentum=0.5)
    for b, a, c in zip(before, model.target_encoder.parameters(), online):
        assert torch.allclose(a, 0.5 * b + 0.5 * c, atol=1e-6)


def test_variance_hinge_penalizes_collapse():
    assert variance_hinge(torch.ones(64, 16)).item() > 0.9
    assert variance_hinge(torch.randn(512, 16)).item() < 0.5


def test_sigreg_penalizes_collapsed_batch():
    torch.manual_seed(0)
    gaussian = sigreg(torch.randn(4096, 8))
    collapsed = sigreg(torch.zeros(4096, 8))
    assert collapsed > gaussian


def test_jepa_loss_finite():
    loss, pred, reg = jepa_loss(torch.randn(4, 2, 16), torch.randn(4, 2, 16), 0.1, "variance_hinge")
    assert torch.isfinite(loss)
    assert pred.item() >= 0


def conditioned_model() -> JEPA1D:
    return JEPA1D(
        in_features=3, embed_dim=16, patch_size=2, encoder_depth=1, nhead=2,
        dim_feedforward=32, predictor_depth=1, n_future=5, ema_momentum=0.9,
        n_conditions=3, horizons=(5, 10, 20),
    )


def test_conditioned_multihorizon_forward_and_loss():
    model = conditioned_model()
    ctx = torch.randn(2, 8, 3)
    fut = torch.randn(2, 20, 3)
    cond = torch.randn(2, 3)
    z_pred, z_target = model(ctx, fut, cond)
    assert set(z_pred) == {"h5", "h10", "h20"}
    assert set(z_target) == {"h5", "h10", "h20"}
    assert all(v.shape == (2, 16) for v in z_pred.values())
    assert all(v.shape == (2, 16) for v in z_target.values())
    loss, pred, reg = jepa_loss(z_pred, z_target, 0.05, "sigreg")
    assert torch.isfinite(loss) and torch.isfinite(pred) and torch.isfinite(reg)


def test_conditioning_changes_prediction():
    model = conditioned_model().eval()
    ctx = torch.randn(1, 8, 3)
    cond_a = torch.zeros(1, 3)
    cond_b = torch.ones(1, 3)
    with torch.no_grad():
        a = model.predict(ctx, cond_a)["h20"]
        b = model.predict(ctx, cond_b)["h20"]
    assert not torch.allclose(a, b)


def test_sigreg_is_deterministic_with_generator():
    z = torch.randn(512, 8)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    assert torch.equal(sigreg(z, generator=g1), sigreg(z, generator=g2))


def test_vicreg_covariance_penalizes_correlated_dims():
    collapsed = vicreg_covariance(torch.ones(128, 8))
    correlated = torch.randn(128, 1) @ torch.ones(1, 8)
    assert collapsed == 0
    assert vicreg_covariance(correlated) > 0
