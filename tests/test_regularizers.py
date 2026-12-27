import numpy as np
import torch

from src.evaluation.eval_ad import f1_optimal_threshold
from src.models.jepa_1d import SADLRegularizer
from src.models.regularizers import PolarReg, polarreg


def test_polarreg_penalizes_collapse():
    torch.manual_seed(0)
    gaussian = polarreg(torch.randn(2048, 8))
    collapsed = polarreg(torch.zeros(2048, 8))
    assert collapsed > gaussian


def test_polarreg_deterministic_with_generator():
    z = torch.randn(512, 8)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    assert torch.equal(polarreg(z, generator=g1), polarreg(z, generator=g2))


def test_polarreg_module_backpropagates():
    reg = PolarReg()
    z = torch.randn(256, 8, requires_grad=True)
    loss = reg(z)
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad is not None and torch.isfinite(z.grad).all()


def test_sadl_penalizes_missing_supply():
    reg = SADLRegularizer()
    torch.manual_seed(0)
    h_good = torch.randn(512, 8)
    h_bad = torch.zeros(512, 8)
    z = torch.randn(256, 8)
    output_reg = torch.tensor(0.0)
    good = reg(h_good, z, output_reg, 1.0)
    bad = reg(h_bad, z, output_reg, 1.0)
    assert bad > good
    assert good < 1e-3


def test_sadl_gradient_reaches_encoder_tokens():
    reg = SADLRegularizer()
    h = torch.randn(512, 8, requires_grad=True)
    z = torch.randn(256, 8)
    out = reg(h, z, torch.tensor(0.5), 1.0)
    assert torch.isfinite(out) and out.item() >= 0
    out.backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()


def test_f1_optimal_threshold_separates_classes():
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.3, 0.4])
    y = np.array([0, 0, 1, 1, 0, 0])
    mask = np.ones_like(y, dtype=bool)
    threshold = f1_optimal_threshold(scores, y, mask)
    assert 0.4 < threshold <= 0.8


def test_f1_optimal_threshold_degenerate_returns_nan():
    scores = np.array([0.1, 0.2, 0.3])
    y = np.zeros(3, dtype=int)
    mask = np.ones(3, dtype=bool)
    assert np.isnan(f1_optimal_threshold(scores, y, mask))
