"""Controlled synthetic degradation generator for the no-free-lunch study (V8 Stage 2).

Produces gauntlet-format rows: x (T, d) sensor features, w (T, c) context,
unit, t (step), y (anomaly flag = life fraction > 0.5) and f (life fraction).

Documented parameters (config dict):
  n_units      number of units                       (default 20)
  T            steps per unit                        (default 200)
  d            sensors                              (default 6)
  K            operating regimes                     (1, 3 or 6)
  r2           context -> sensor linear R^2 target   (0.1 / 0.5 / 0.9)
  mapping      "lin" or "nl" (tanh quadratic)        context effect shape
  offset       unit offset scale                     (0.5 small / 2.0 large)
  noise        observation noise sd                  (1.0)
  onset        [lo, hi] degradation onset as life fraction (default 0.4-0.7)
  dtype        "drift" | "dynamics" | "variance" | "regime_dep"
  coverage     "seen" (every unit visits every regime) or "unseen" (one unit
               owns regime K-1, the others never visit it)
  ctx_noise    sd added to the observed context channel (0.0 / 0.2)

The generator is not tuned to favor any method: each dtype is a textbook
degradation process, the mapping strengths span weak to strong context, and the
grid includes settings where distance methods should win, where per-unit
baselines should win, and where nothing should (no degradation effect).

Usage (library): from synth_degradation import generate; d = generate(cfg, seed)
"""
from __future__ import annotations

import numpy as np


DEFAULTS = dict(n_units=20, T=200, d=6, K=3, r2=0.5, mapping="lin", offset=0.5,
                noise=1.0, onset=(0.4, 0.7), dtype="drift", coverage="seen",
                ctx_noise=0.0, c_dim=2)


def _ctx_effect(ctx, mapping, d, rng):
    proj = rng.normal(size=(ctx.shape[1], d))
    if mapping == "lin":
        return ctx @ proj
    q = ctx @ proj
    return np.tanh(q) + 0.3 * q ** 2


def generate(cfg: dict, seed: int = 0) -> dict:
    c = dict(DEFAULTS)
    c.update(cfg)
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(c["K"], c["c_dim"])) * 2.0
    proj_scale = np.sqrt(c["r2"] / max(1e-6, 1 - c["r2"])) * c["noise"]
    eff = _ctx_effect(centers, c["mapping"], c["d"], np.random.default_rng(1234)) * proj_scale
    xs, ws, units, ts, fs = [], [], [], [], []
    for u in range(c["n_units"]):
        T = c["T"]
        if c["coverage"] == "unseen" and u == c["n_units"] - 1:
            regimes = np.full(T, c["K"] - 1)
        else:
            if c["coverage"] == "unseen":
                regimes = rng.integers(0, max(1, c["K"] - 1), size=T)
            else:
                regimes = rng.integers(0, c["K"], size=T)
            # sticky regimes (random walk segments of length ~ 20)
            for s in range(0, T, 20):
                regimes[s:s + 20] = regimes[s]
        ctx = centers[regimes] + rng.normal(scale=0.2, size=(T, c["c_dim"]))
        base = eff[regimes] + rng.normal(size=(T, c["d"])) * c["noise"]
        base += rng.normal(size=c["d"]) * c["offset"]  # unit offset
        t = np.arange(T)
        onset = int(rng.uniform(*c["onset"]) * T)
        prog = np.clip((t - onset) / max(1, T - onset), 0, 1)
        x = base.copy()
        if c["dtype"] == "drift":
            slope = rng.normal(size=c["d"]) * (rng.random(c["d"]) < 0.34)
            x += prog[:, None] * slope[None, :] * 3.0
        elif c["dtype"] == "variance":
            x += rng.normal(size=(T, c["d"])) * c["noise"] * prog[:, None] * 3.0
        elif c["dtype"] == "dynamics":
            e = rng.normal(size=T)
            ar, v = np.zeros(T), 0.0
            phi = 0.2 + 0.6 * prog  # autocorrelation rises while variance is matched
            for i in range(1, T):
                v = phi[i] * v + np.sqrt(1 - phi[i] ** 2) * e[i]
                ar[i] = v
            x[:, 0] += ar * 2.0
        elif c["dtype"] == "regime_dep":
            mask = regimes == (c["K"] - 1)
            x += (prog * mask)[:, None] * rng.normal(size=c["d"])[None, :] * 4.0
        w = ctx + rng.normal(scale=c["ctx_noise"], size=ctx.shape)
        f = t / (T - 1)
        xs.append(x); ws.append(w)
        units.append(np.full(T, u)); ts.append(t); fs.append(f)
    x = np.concatenate(xs); w = np.concatenate(ws)
    unit = np.concatenate(units); t = np.concatenate(ts); f = np.concatenate(fs)
    return {"x": x, "w": w, "unit": unit, "t": t, "f": f, "y": (f > 0.5).astype(int), "cfg": c}


def marginal_stats(x: np.ndarray) -> dict:
    from scipy.stats import kurtosis, skew
    return {"mean_abs": float(np.abs(x).mean()), "std": float(x.std()),
            "skew_abs": float(np.abs(skew(x.ravel()))), "kurt": float(kurtosis(x.ravel()))}


if __name__ == "__main__":
    d = generate({}, seed=0)
    print("rows", d["x"].shape, "units", len(np.unique(d["unit"])), "y rate", d["y"].mean())
    print(marginal_stats(d["x"]))
