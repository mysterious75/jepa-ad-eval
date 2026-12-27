"""Physics-informed, training-free feature maps for C-MAPSS windows.

Every map follows the same contract: ``fit`` receives ONLY healthy training
rows (sensors, raw operating settings, optional per-engine groups) and
``transform`` is stateless. The screening script is responsible for passing
healthy rows only; ``fit`` re-checks nothing so the leakage tests can assert
that transform output does not depend on any later data.

Sensor symbol mapping (s1..s21 -> Saxena 2008 Table 2 quantities) is the
community mapping, tagged [secondary] in the docs: the dataset readme does not
specify the column order.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import PolynomialFeatures

SENSOR_NAMES = ("T2", "T24", "T30", "T50", "P2", "P15", "P30", "Nf", "Nc", "epr", "Ps30",
                "phi", "NRf", "NRc", "BPR", "farB", "htBleed", "Nf_dmd", "PCNfR_dmd",
                "W31", "W32")
TEMP_IDX = (0, 1, 2, 3)
PRESS_IDX = (4, 5, 6, 10)
SPEED_IDX = (7, 8, 12, 13, 17, 18)
N_REGIMES = 6
EPS = 1e-9


def load_raw(path) -> np.ndarray:
    return np.loadtxt(path, dtype=np.float64)


def raw_index(raw: np.ndarray) -> dict[tuple[int, int], int]:
    return {(int(u), int(c)): i for i, (u, c) in enumerate(zip(raw[:, 0], raw[:, 1]))}


def window_rows(raw: np.ndarray, engine: np.ndarray, end_cycle: np.ndarray,
                index: dict | None = None):
    """Raw settings and sensors for the row at each window's end cycle."""
    idx = raw_index(raw) if index is None else index
    rows = np.array([idx[(int(e), int(c))] for e, c in zip(engine, end_cycle)])
    return raw[rows, 2:5], raw[rows, 5:26]


def ambient(alt_ft: np.ndarray, mach: np.ndarray):
    """ISA ambient temperature/pressure and ram-corrected theta/delta."""
    h = np.clip(alt_ft * 0.3048, 0.0, None)
    t_amb = 288.15 - 0.0065 * h
    p_amb = 101325.0 * (1.0 - 6.8756e-6 * h) ** 5.2559
    theta = (t_amb / 288.15) * (1.0 + 0.2 * mach ** 2)
    delta = (p_amb / 101325.0) * (1.0 + 0.2 * mach ** 2) ** 3.5
    return theta, delta


class Standardizer:
    def fit(self, x: np.ndarray) -> "Standardizer":
        self.mu = x.mean(0)
        self.sd = x.std(0) + 1e-12
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sd


class CorrectedParameters:
    """1a: gas-turbine corrected parameters x / theta^a / delta^b.

    Temperatures: a=1, b=0. Pressures: a=0, b=1. Speeds: a=0.5, b=0.
    Other quantities (ratios, flows) are left uncorrected and reported as such.
    """

    name = "1a_corrected"

    def __init__(self):
        self.std = Standardizer()

    def fit(self, sensors, settings, groups=None):
        self.std.fit(self._correct(sensors, settings))
        return self

    @staticmethod
    def _correct(sensors, settings):
        theta, delta = ambient(settings[:, 0], settings[:, 1])
        x = sensors.copy()
        for i in TEMP_IDX:
            x[:, i] /= theta
        for i in PRESS_IDX:
            x[:, i] /= delta
        for i in SPEED_IDX:
            x[:, i] /= np.sqrt(theta)
        return x

    def transform(self, sensors, settings, groups=None):
        return self.std.transform(self._correct(sensors, settings))


class ConditionalResidual:
    """1b: healthy-only f(altitude, Mach, TRA) per sensor, scored by residual.

    fit_model: regime_mean | poly2 | gbr | mlp
    """

    name = "1b_residual"

    def __init__(self, fit_model="poly2", whiten=False):
        self.fit_model = fit_model
        self.whiten = whiten
        self.name = f"1b_residual_{fit_model}{'_w' if whiten else ''}"

    def fit(self, sensors, settings, groups=None):
        self._means = sensors.mean(0)
        self._sds = sensors.std(0) + 1e-12
        x = (sensors - self._means) / self._sds
        self.model = self._fit_model(x, settings)
        res = self._residual(x, settings)
        self.res_mu = res.mean(0)
        cov = np.cov(res, rowvar=False) + 1e-6 * np.eye(res.shape[1])
        self.res_w = np.linalg.inv(cov)
        return self

    def _fit_model(self, x, settings):
        if self.fit_model == "regime_mean":
            km = KMeans(n_clusters=N_REGIMES, random_state=0, n_init=10).fit(settings)
            means = np.stack([x[km.labels_ == r].mean(0) if (km.labels_ == r).any()
                              else x.mean(0) for r in range(N_REGIMES)])
            return ("regime", km, means)
        if self.fit_model == "poly2":
            pf = PolynomialFeatures(2, include_bias=True)
            z = pf.fit_transform(settings)
            coef, *_ = np.linalg.lstsq(z, x, rcond=None)
            return ("poly", pf, coef)
        if self.fit_model == "gbr":
            return ("gbr", [GradientBoostingRegressor(n_estimators=100, max_depth=3,
                                                     random_state=0).fit(settings, x[:, j])
                            for j in range(x.shape[1])])
        if self.fit_model == "mlp":
            return ("mlp", [MLPRegressor(hidden_layer_sizes=(32, 32), max_iter=300, random_state=0)
                            .fit(settings, x[:, j]) for j in range(x.shape[1])])
        raise ValueError(self.fit_model)

    def _predict(self, settings):
        kind = self.model[0]
        if kind == "regime":
            _, km, means = self.model
            return means[km.predict(settings)]
        if kind == "poly":
            _, pf, coef = self.model
            return pf.transform(settings) @ coef
        _, models = self.model
        return np.stack([m.predict(settings) for m in models], axis=1)

    def _residual(self, x, settings):
        return x - self._predict(settings)

    def transform(self, sensors, settings, groups=None):
        x = (sensors - self._means) / self._sds
        res = self._residual(x, settings)
        if self.whiten:
            return (res - self.res_mu) @ np.linalg.cholesky(self.res_w).T
        return res

    def l2(self, sensors, settings, groups=None):
        return np.linalg.norm(self.transform(sensors, settings), axis=1)

    def mahal(self, sensors, settings, groups=None):
        r = self.transform(sensors, settings) - self.res_mu if not self.whiten else \
            self.transform(sensors, settings)
        return np.einsum("ij,jk,ik->i", r, self.res_w, r)


class ConsistencyFeatures:
    """1c: station ratios/rises that should stay stable for a healthy engine."""

    name = "1c_consistency"
    FEATURES = ("pr_hpc_P30_P2", "pr_static_Ps30_P2", "t_rise_lpc", "t_drop_lpt",
                "phi_over_Ps30", "bpr", "nf_over_nc", "coolant_ratio")

    def __init__(self):
        self.std = Standardizer()

    @staticmethod
    def _compute(sensors):
        s = sensors
        out = np.stack([
            s[:, 6] / (s[:, 4] + EPS),
            s[:, 10] / (s[:, 4] + EPS),
            s[:, 2] - s[:, 1],
            s[:, 2] - s[:, 3],
            s[:, 11] / (s[:, 10] + EPS),
            s[:, 14],
            s[:, 7] / (s[:, 8] + EPS),
            s[:, 19] / (s[:, 20] + EPS),
        ], axis=1)
        return out

    def fit(self, sensors, settings, groups=None):
        f = self._compute(sensors)
        self.std.fit(f)
        self.settings_r2 = []
        pf = PolynomialFeatures(2, include_bias=True)
        z = pf.fit_transform(settings)
        for j in range(f.shape[1]):
            coef, *_ = np.linalg.lstsq(z, f[:, j], rcond=None)
            pred = z @ coef
            ss_res = ((f[:, j] - pred) ** 2).sum()
            ss_tot = ((f[:, j] - f[:, j].mean()) ** 2).sum() + EPS
            self.settings_r2.append(float(1 - ss_res / ss_tot))
        return self

    def transform(self, sensors, settings, groups=None):
        return self.std.transform(self._compute(sensors))


class SlowFast:
    """1d: Savitzky-Golay split per engine; returns the slow component."""

    name = "1d_slow"

    def __init__(self, window=51, poly=2):
        self.window = window
        self.poly = poly
        self.std = Standardizer()

    def _filter(self, sensors, groups):
        out = np.empty_like(sensors)
        order = np.argsort(groups, kind="stable")
        g = np.asarray(groups)[order]
        x = sensors[order]
        bounds = np.flatnonzero(np.diff(g)) + 1
        for chunk in np.split(np.arange(len(g)), bounds):
            seg = x[chunk]
            w = min(self.window, len(seg) if len(seg) % 2 else len(seg) - 1)
            if w <= self.poly:
                out[order[chunk]] = seg
            else:
                sm = savgol_filter(seg, w, self.poly, axis=0)
                shift = w // 2
                causal = np.vstack([seg[:shift], sm[:-shift]]) if shift else sm
                out[order[chunk]] = causal
        return out

    def fit(self, sensors, settings, groups):
        self.std.fit(self._filter(sensors, groups))
        return self

    def transform(self, sensors, settings, groups):
        return self.std.transform(self._filter(sensors, groups))


class EDMD:
    """1e: extended DMD (polynomial dictionary) on healthy transitions.

    Score = max over horizons 1..H of the learned linear multi-step
    prediction error. Eigenvalue drift can be read from self.eigvals.
    """

    name = "1e_edmd"

    def __init__(self, horizons=20, degree=2, ridge=1e-6):
        self.horizons = horizons
        self.degree = degree
        self.ridge = ridge

    def fit(self, sensors, settings, groups):
        self.std = Standardizer().fit(sensors)
        self.set_std = Standardizer().fit(settings)
        x = np.hstack([self.std.transform(sensors), self.set_std.transform(settings)])
        self.pf = PolynomialFeatures(self.degree, include_bias=False)
        z = self.pf.fit_transform(x)
        pairs = np.flatnonzero(np.diff(groups) == 0)
        a = z[pairs]
        b = z[pairs + 1]
        gram = a.T @ a + self.ridge * np.trace(a.T @ a) / a.shape[1] * np.eye(a.shape[1])
        self.A = np.linalg.solve(gram, a.T @ b)
        self.eigvals = np.linalg.eigvals(self.A)
        self.pows = [np.eye(self.A.shape[0])]
        for _ in range(self.horizons):
            self.pows.append(self.pows[-1] @ self.A)
        return self

    def transform(self, sensors, settings, groups):
        """Causal score: deviation of x_t from A^h x_{t-h}, max over horizons.

        Only PAST rows are used at every window, so the score is computable
        online.
        """
        x = np.hstack([self.std.transform(sensors), self.set_std.transform(settings)])
        z = self.pf.transform(x)
        errs = np.full((len(z), self.horizons), np.nan)
        for h in range(1, self.horizons + 1):
            past = np.full_like(z, np.nan)
            ok = np.zeros(len(z), bool)
            for i in range(h, len(z)):
                if groups[i - h] == groups[i]:
                    past[i] = z[i - h]
                    ok[i] = True
            pred = past @ self.pows[h].T
            errs[ok, h - 1] = np.linalg.norm(z[ok] - pred[ok], axis=1)
        filled = np.where(np.isnan(errs), -np.inf, errs)
        out = filled.max(axis=1)
        worst = filled.max()
        out[~np.isfinite(out)] = worst if np.isfinite(worst) else 0.0
        return out[:, None]


class OTAlign:
    """1f: Gaussian optimal-transport alignment of each regime to a reference."""

    name = "1f_ot"

    def __init__(self):
        pass

    def fit(self, sensors, settings, groups=None):
        self.std = Standardizer().fit(sensors)
        x = self.std.transform(sensors)
        self.km = KMeans(n_clusters=N_REGIMES, random_state=0, n_init=10).fit(settings)
        counts = np.bincount(self.km.labels_, minlength=N_REGIMES)
        self.ref = int(np.argmax(counts))
        self.params = []
        for r in range(N_REGIMES):
            m = self.km.labels_ == r
            if m.sum() < 5:
                self.params.append(None)
                continue
            mu = x[m].mean(0)
            cov = np.cov(x[m], rowvar=False) + 1e-6 * np.eye(x.shape[1])
            w, v = np.linalg.eigh(cov)
            self.params.append((mu, v * np.sqrt(np.clip(w, 1e-9, None))))
        self.ref_mu, self.ref_root = self.params[self.ref][:2]
        return self

    def transform(self, sensors, settings, groups=None):
        x = self.std.transform(sensors)
        labels = self.km.predict(settings)
        out = x.copy()
        for r in range(N_REGIMES):
            p = self.params[r]
            if p is None:
                continue
            m = labels == r
            mu, root = p
            z = np.linalg.solve(root, (x[m] - mu).T).T
            out[m] = z @ self.ref_root.T + self.ref_mu
        return out


METHODS = {
    "1a_corrected": lambda: CorrectedParameters(),
    "1b_regmean": lambda: ConditionalResidual("regime_mean"),
    "1b_poly2": lambda: ConditionalResidual("poly2"),
    "1b_gbr": lambda: ConditionalResidual("gbr"),
    "1b_mlp": lambda: ConditionalResidual("mlp"),
    "1b_poly2_w": lambda: ConditionalResidual("poly2", whiten=True),
    "1c_consistency": lambda: ConsistencyFeatures(),
    "1d_slow": lambda: SlowFast(),
    "1e_edmd": lambda: EDMD(),
    "1f_ot": lambda: OTAlign(),
}
