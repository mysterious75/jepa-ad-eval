"""Representation regularizers: SIGReg and PolarReg.

SIGReg matches random 1-D projections of the batch to a standard normal with an
Epps-Pulley characteristic-function test. PolarReg instead factorizes the
embedding into radius and direction and matches each marginal separately:
the radius against chi_d quantiles and the projected direction against the
Beta((d-1)/2, (d-1)/2) law of a uniform sphere, using ranked quantile targets.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats


def sigreg(
    z: torch.Tensor,
    n_slices: int = 256,
    n_points: int = 17,
    t_max: float = 5.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    z = z.reshape(-1, z.size(-1))
    z = z - z.mean(dim=0, keepdim=True)
    z = z / z.std().clamp_min(1e-6)
    d = z.size(-1)
    if generator is None:
        u = torch.randn(n_slices, d, device=z.device)
    else:
        u = torch.randn(n_slices, d, device=z.device, generator=generator)
    u = F.normalize(u, dim=1)
    h = z @ u.t()
    t = torch.linspace(0.0, t_max, n_points, device=z.device)
    ht = h.unsqueeze(-1) * t
    cos_mean = ht.cos().mean(0)
    sin_mean = ht.sin().mean(0)
    gauss = torch.exp(-0.5 * t ** 2)
    err = (cos_mean - gauss) ** 2 + sin_mean ** 2
    return (err * gauss).mean()


def _ranked_quantile_loss(values: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    ordered = values.sort(dim=0).values
    return (ordered - targets.reshape(-1, *([1] * (ordered.ndim - 1)))).square().mean()


def polarreg(
    z: torch.Tensor,
    n_dirs: int = 64,
    eps: float = 1e-6,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    z = z.reshape(-1, z.size(-1)).float()
    n, d = z.shape
    if n < 2:
        return z.new_zeros(())
    radius = z.norm(dim=-1).clamp_min(eps)
    direction = z / radius.unsqueeze(-1)
    probs = ((torch.arange(n, device=z.device, dtype=torch.float32) + 0.5) / n).clamp(
        1e-4, 1.0 - 1e-4
    )
    magnitude_targets = torch.as_tensor(
        np.sqrt(stats.chi2.ppf(probs.cpu().numpy(), df=d)), dtype=torch.float32
    ).to(z.device)
    magnitude_loss = _ranked_quantile_loss(radius, magnitude_targets)

    if generator is None:
        dirs = torch.randn(n_dirs, d, device=z.device)
    else:
        dirs = torch.randn(n_dirs, d, device=z.device, generator=generator)
    dirs = F.normalize(dirs, dim=1)
    projections = direction @ dirs.t()

    a = (d - 1) / 2.0
    beta_targets = 2.0 * torch.as_tensor(
        stats.beta.ppf(probs.cpu().numpy(), a, a), dtype=torch.float32
    ) - 1.0
    beta_targets = beta_targets.to(z.device)
    ordered = projections.sort(dim=0).values
    direction_loss = (ordered - beta_targets.unsqueeze(-1)).square().mean()
    return magnitude_loss + direction_loss


class PolarReg(torch.nn.Module):
    def __init__(self, n_dirs: int = 64, eps: float = 1e-6):
        super().__init__()
        self.n_dirs = int(n_dirs)
        self.eps = float(eps)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return polarreg(z, n_dirs=self.n_dirs, eps=self.eps)
