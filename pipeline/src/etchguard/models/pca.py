"""E: PCA T² + SPE on B's context-standardized signed z (fab-standard FDC, Module 2).

Per tool: PCA on fit-slice z; keep components reaching `variance`. phi = SPE/δ²_α + T²/T²_α with
empirical 99% limits on the fit slice. explain() = SPE contribution per channel (signed residual).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etchguard.models.base import EXPLAIN_COLUMNS, PickleMixin, ToolCalibrator, finish_scores
from etchguard.models.robust_z import RobustZ

CLIP = 20.0


class PCAT2SPE(PickleMixin):
    id = "E"

    def __init__(self, channels, variance: float = 0.95, support_bins: int = 100,
                 support_runs: int = 5, alpha: float = 0.99, floor_frac: float = 0.01):
        self.channels = list(channels)
        self.variance, self.alpha = variance, alpha
        self.params = {"variance": variance, "floor_frac": floor_frac}
        self.b = RobustZ(channels, support_bins, support_runs, floor_frac=floor_frac)

    def _z(self, bins):
        return np.clip(self.b.signed_z(bins).to_numpy(dtype=float), -CLIP, CLIP)

    def fit(self, ref: pd.DataFrame, cfg=None) -> PCAT2SPE:
        ref = ref[ref["status"] == "ok"]
        self.b.fit(ref, cfg)
        fit = ref[ref["ref_slice"] == "fit"]
        z = self._z(fit)
        self.models = {}
        for tool in fit["tool"].unique():
            m = (fit["tool"] == tool).to_numpy() & np.isfinite(z).all(axis=1)
            X = z[m]
            mu = X.mean(axis=0)
            U, S, Vt = np.linalg.svd(X - mu, full_matrices=False)
            lam = S**2 / max(len(X) - 1, 1)
            k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.variance) + 1)
            k = min(k, len(lam))
            P = Vt[:k].T
            t2, spe = self._stats(X, mu, P, lam[:k])
            self.models[tool] = {"mu": mu, "P": P, "lam": np.maximum(lam[:k], 1e-9), "k": k,
                                 "t2_lim": max(np.quantile(t2, self.alpha), 1e-9),
                                 "spe_lim": max(np.quantile(spe, self.alpha), 1e-9)}
        cal = ref[ref["ref_slice"] == "cal"]
        self.cal = ToolCalibrator().fit(cal["tool"].to_numpy(), self._phi(cal)[0])
        return self

    @staticmethod
    def _stats(X, mu, P, lam):
        T = (X - mu) @ P
        t2 = (T**2 / lam).sum(axis=1)
        R = (X - mu) - T @ P.T
        return t2, (R**2).sum(axis=1)

    def _phi(self, bins):
        z = self._z(bins)
        phi = np.full(len(bins), np.nan)
        resid = np.full_like(z, np.nan)
        tools = bins["tool"].to_numpy()
        for tool, m in self.models.items():
            ix = tools == tool
            if not ix.any():
                continue
            X = z[ix]
            t2, spe = self._stats(X, m["mu"], m["P"], m["lam"])
            phi[ix] = spe / m["spe_lim"] + t2 / m["t2_lim"]
            T = (X - m["mu"]) @ m["P"]
            resid[ix] = (X - m["mu"]) - T @ m["P"].T
        return phi, resid, z

    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        phi, _, _ = self._phi(bins)
        base = self.b.score(bins)
        s = self.cal.transform(bins["tool"].to_numpy(), phi)
        out = finish_scores(bins.assign(status=base["status"]), s,
                            base["support_level"].to_numpy())
        return out

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        _, resid, z = self._phi(bins)
        n, C = z.shape
        return pd.DataFrame({
            "bin": np.repeat(bins.index.to_numpy(), C), "variable": np.tile(self.channels, n),
            "observed": z.ravel(), "expected": (z - resid).ravel(), "residual": resid.ravel(),
            "signed_z": resid.ravel()})[EXPLAIN_COLUMNS]
