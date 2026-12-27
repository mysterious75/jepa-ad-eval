"""1D-JEPA model for time-series anomaly detection.

Design:
- sin-cos positional encoding
- optional operational-condition encoder with FiLM modulation
- cross-attention predictor with learned future queries
- optional multi-resolution horizon heads
- EMA target encoder with stop-grad
- normalized latent loss
- variance-hinge, SIGReg, or VICReg-covariance anti-collapse terms
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pe(n_tokens: int, dim: int, device=None) -> torch.Tensor:
    pos = torch.arange(n_tokens, device=device).float().unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
    pe = torch.zeros(n_tokens, dim, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


def _apply_film(x: torch.Tensor, condition: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
    if condition is None:
        return x
    gamma, beta = condition
    return x * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)


class ConditionEncoder(nn.Module):
    """MLP from operational settings to FiLM scale and shift."""

    def __init__(self, n_conditions: int = 3, embed_dim: int = 128, hidden_dim: int | None = None):
        super().__init__()
        hidden = hidden_dim or max(embed_dim, 32)
        self.net = nn.Sequential(
            nn.Linear(n_conditions, hidden),
            nn.GELU(),
            nn.Linear(hidden, 2 * embed_dim),
        )

    def forward(self, conditions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        conditions = conditions.float()
        if conditions.ndim == 3:
            conditions = conditions.mean(dim=1)
        gamma, beta = self.net(conditions).chunk(2, dim=-1)
        return gamma, beta


class PatchEmbed1D(nn.Module):
    def __init__(self, in_features: int, embed_dim: int, patch_size: int):
        super().__init__()
        self.proj = nn.Conv1d(in_features, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(x.transpose(1, 2)).transpose(1, 2)
        return self.norm(z)


class Encoder1D(nn.Module):
    def __init__(
        self,
        in_features: int,
        embed_dim: int = 128,
        patch_size: int = 4,
        depth: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.patch = PatchEmbed1D(in_features, embed_dim, patch_size)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            dropout=dropout,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)

    def forward(
        self,
        x: torch.Tensor,
        condition: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        z = self.patch(x)
        z = z + sinusoidal_pe(z.size(1), z.size(2), z.device)
        z = _apply_film(z, condition)
        z = self.transformer(z)
        return _apply_film(z, condition)


class Predictor1D(nn.Module):
    def __init__(
        self,
        embed_dim: int = 128,
        nhead: int = 4,
        depth: int = 2,
        n_future: int = 5,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, n_future, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            dropout=dropout,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=depth)
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(
        self,
        z_context: torch.Tensor,
        condition: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        q = self.queries.expand(z_context.size(0), -1, -1)
        q = _apply_film(q, condition)
        out = self.norm_out(self.decoder(q, z_context))
        return _apply_film(out, condition)


class MultiHorizonPredictor1D(nn.Module):
    """Shared future tokens with one pooled projection per prediction horizon."""

    def __init__(
        self,
        embed_dim: int = 128,
        nhead: int = 4,
        depth: int = 2,
        n_future: int = 5,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
        horizons: tuple[int, ...] = (5, 10, 20),
    ):
        super().__init__()
        self.horizons = tuple(horizons)
        self.base = Predictor1D(embed_dim, nhead, depth, n_future, dim_feedforward, dropout)
        self.heads = nn.ModuleDict({
            f"h{h}": nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )
            for h in self.horizons
        })
        self.pools = nn.ModuleDict({
            f"h{h}": nn.Linear(embed_dim, 1) for h in self.horizons
        })

    def forward(
        self,
        z_context: torch.Tensor,
        condition: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        shared = self.base(z_context, condition)
        out: dict[str, torch.Tensor] = {}
        for horizon in self.horizons:
            key = f"h{horizon}"
            tokens = self.heads[key](shared)
            weights = torch.softmax(self.pools[key](tokens).squeeze(-1), dim=1)
            out[key] = (tokens * weights.unsqueeze(-1)).sum(dim=1)
        return out


class JEPA1D(nn.Module):
    def __init__(
        self,
        in_features: int,
        embed_dim: int = 128,
        patch_size: int = 4,
        encoder_depth: int = 4,
        nhead: int = 4,
        dim_feedforward: int = 512,
        predictor_depth: int = 2,
        n_future: int = 5,
        dropout: float = 0.0,
        ema_momentum: float = 0.996,
        n_conditions: int = 0,
        horizons: tuple[int, ...] | None = None,
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.n_conditions = int(n_conditions)
        self.horizons = tuple(horizons) if horizons else None
        self.condition_encoder = (
            ConditionEncoder(self.n_conditions, embed_dim) if self.n_conditions > 0 else None
        )
        self.context_encoder = Encoder1D(
            in_features, embed_dim, patch_size, encoder_depth, nhead, dim_feedforward, dropout
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        if self.horizons:
            n_future_tokens = max(
                int(n_future),
                max(math.ceil(h / self.patch_size) for h in self.horizons),
            )
            self.predictor = MultiHorizonPredictor1D(
                embed_dim, nhead, predictor_depth, n_future_tokens,
                dim_feedforward, dropout, self.horizons,
            )
        else:
            self.predictor = Predictor1D(
                embed_dim, nhead, predictor_depth, n_future, dim_feedforward, dropout
            )
        self.ema_momentum = ema_momentum
        self.embed_dim = embed_dim
        self.n_future = n_future

    @torch.no_grad()
    def update_target(self, momentum: float | None = None) -> None:
        m = self.ema_momentum if momentum is None else momentum
        for q, k in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            k.mul_(m).add_(q, alpha=1.0 - m)

    def condition_embedding(
        self, conditions: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        if self.condition_encoder is None or conditions is None:
            return None
        return self.condition_encoder(conditions)

    def pool_future_tokens(self, z_target: torch.Tensor, horizon: int) -> torch.Tensor:
        n_tokens = z_target.size(1)
        if n_tokens == 0:
            return z_target.mean(dim=1)
        indices: list[int] = []
        weights: list[float] = []
        covered = 0
        for i in range(n_tokens):
            weight = min(self.patch_size, horizon - covered)
            if weight <= 0:
                break
            indices.append(i)
            weights.append(weight / self.patch_size)
            covered += weight
        if not indices:
            indices, weights = [0], [1.0]
        w = torch.tensor(weights, device=z_target.device, dtype=z_target.dtype).view(1, -1, 1)
        return (z_target[:, indices] * w).sum(dim=1) / w.sum()

    def pool_predictions(self, z_pred: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
        if isinstance(z_pred, dict):
            return torch.stack([z_pred[k] for k in z_pred], dim=1).mean(dim=1)
        return z_pred.mean(dim=1)

    def forward(
        self,
        context_x: torch.Tensor,
        target_x: torch.Tensor,
        conditions: torch.Tensor | None = None,
        return_context: bool = False,
    ):
        condition = self.condition_embedding(conditions)
        z_context = self.context_encoder(context_x, condition)
        z_pred = self.predictor(z_context, condition)
        with torch.no_grad():
            z_target = self.target_encoder(target_x, condition)
        if isinstance(z_pred, dict):
            z_target = {
                key: self.pool_future_tokens(z_target, int(key[1:]))
                for key in z_pred
            }
        else:
            n_tokens = min(z_pred.size(1), z_target.size(1))
            z_pred, z_target = z_pred[:, :n_tokens], z_target[:, :n_tokens]
        if return_context:
            return z_pred, z_target, z_context
        return z_pred, z_target

    def predict(
        self,
        context_x: torch.Tensor,
        conditions: torch.Tensor | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        condition = self.condition_embedding(conditions)
        return self.predictor(self.context_encoder(context_x, condition), condition)

    def encode_context(
        self,
        context_x: torch.Tensor,
        conditions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.context_encoder(context_x, self.condition_embedding(conditions))

    @torch.no_grad()
    def encode_target(
        self,
        target_x: torch.Tensor,
        conditions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.target_encoder(target_x, self.condition_embedding(conditions))


def variance_hinge(z: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    z = z.reshape(-1, z.size(-1))
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(gamma - std).mean()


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


def vicreg_covariance(z: torch.Tensor) -> torch.Tensor:
    z = z.reshape(-1, z.size(-1))
    z = z - z.mean(dim=0, keepdim=True)
    n = max(z.size(0) - 1, 1)
    cov = (z.t() @ z) / n
    off_diag = cov - torch.diag_embed(torch.diagonal(cov))
    return (off_diag ** 2).sum() / z.size(-1)


def jepa_loss(
    z_pred: torch.Tensor | dict[str, torch.Tensor],
    z_target: torch.Tensor | dict[str, torch.Tensor],
    lambda_reg: float = 0.05,
    regularizer: str = "sigreg",
    lambda_cov: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if isinstance(z_pred, dict):
        z_target_dict = z_target if isinstance(z_target, dict) else {}
        losses = []
        for key, value in z_pred.items():
            target = z_target_dict[key]
            losses.append(
                F.smooth_l1_loss(F.normalize(value, dim=-1), F.normalize(target.detach(), dim=-1))
            )
        pred_loss = torch.stack(losses).mean()
        z_flat = torch.cat([value for value in z_pred.values()], dim=0)
    else:
        n_tokens = min(z_pred.size(1), z_target.size(1))
        z_pred_n = F.normalize(z_pred[:, :n_tokens], dim=-1)
        z_target_n = F.normalize(z_target[:, :n_tokens].detach(), dim=-1)
        pred_loss = F.smooth_l1_loss(z_pred_n, z_target_n)
        z_flat = z_pred.reshape(-1, z_pred.size(-1))

    if regularizer == "variance_hinge":
        reg = variance_hinge(z_flat)
    elif regularizer == "sigreg":
        reg = sigreg(z_flat)
    elif regularizer == "polarreg":
        from src.models.regularizers import polarreg

        reg = polarreg(z_flat)
    elif regularizer in ("none", "off"):
        reg = torch.zeros((), device=z_flat.device)
    else:
        raise ValueError(f"unknown regularizer: {regularizer}")
    if lambda_cov > 0:
        reg = reg + lambda_cov * vicreg_covariance(z_flat)
    if regularizer in ("sigreg", "polarreg") and reg.requires_grad:
        loss = (1.0 - lambda_reg) * pred_loss + lambda_reg * reg
    else:
        loss = pred_loss + lambda_reg * reg
    return loss, pred_loss, reg


def excitation_capacity(
    values: torch.Tensor, snr: float = 9.0, eps: float = 1e-6
) -> torch.Tensor:
    """Scale-free finite-SNR spectral capacity of a representation (SADL).

    Normalizes the population covariance by total uncentered energy, so a
    shared mean consuming representation energy lowers the score as much as
    covariance rank loss does. Bounded in [0, 1]; equals one only for an
    isotropic marginal.
    """
    flat = values.reshape(-1, values.size(-1)).float()
    centered = flat - flat.mean(dim=0, keepdim=True)
    covariance = centered.t() @ centered / float(flat.size(0))
    total_energy = flat.square().mean().clamp_min(eps)
    relative = covariance / total_energy
    eye = torch.eye(relative.size(0), device=relative.device, dtype=relative.dtype)
    sign, logdet = torch.linalg.slogdet(eye + snr * relative)
    maximum = relative.size(0) * math.log1p(snr)
    return (logdet / maximum).clamp(0.0, 1.0)


class SADLRegularizer(nn.Module):
    """Supply-demand bridge on the encoder output H (SADL, 2611.21596).

    Implements the reference ``reference_excitation_only_free_energy`` mode:
    the supply is the relative excitation capacity of H, the demand is the
    endpoint-calibrated output health q_z = 1 - D(z)/D(0) blended with the
    attainable excitation capacity of the projected latents Z. The penalty is
    one-sided: it activates only when supply falls short of demand.
    """

    def __init__(self, snr: float = 9.0, demand_alpha: float = 0.0, eps: float = 1e-6):
        super().__init__()
        self.snr = float(snr)
        self.demand_alpha = float(demand_alpha)
        self.eps = float(eps)

    def forward(
        self,
        h_tokens: torch.Tensor,
        z_latents: torch.Tensor,
        output_reg: torch.Tensor,
        output_reg_zero: torch.Tensor | float,
    ) -> torch.Tensor:
        supply = excitation_capacity(h_tokens, snr=self.snr, eps=self.eps)
        with torch.no_grad():
            attainable = excitation_capacity(z_latents.detach(), snr=self.snr, eps=self.eps)
            d0 = torch.as_tensor(
                output_reg_zero, device=output_reg.device, dtype=output_reg.dtype
            ).clamp_min(self.eps)
            health = (1.0 - output_reg.detach().float() / d0).clamp(0.0, 1.0)
            target = health.pow(1.0 - self.demand_alpha) * attainable.pow(self.demand_alpha)
        gap = F.relu(torch.log(target + self.eps) - torch.log(supply + self.eps))
        return gap.square()


def build_model(model_cfg: dict, in_features: int, ema_momentum: float) -> JEPA1D:
    horizons = model_cfg.get("horizons")
    return JEPA1D(
        in_features=in_features,
        embed_dim=model_cfg["embed_dim"],
        patch_size=model_cfg["patch_size"],
        encoder_depth=model_cfg["encoder_depth"],
        nhead=model_cfg["nhead"],
        dim_feedforward=model_cfg.get("dim_feedforward", 512),
        predictor_depth=model_cfg["predictor_depth"],
        n_future=model_cfg["n_future"],
        dropout=model_cfg.get("dropout", 0.0),
        ema_momentum=ema_momentum,
        n_conditions=int(model_cfg.get("n_conditions", 0)),
        horizons=tuple(int(h) for h in horizons) if horizons else None,
    )
