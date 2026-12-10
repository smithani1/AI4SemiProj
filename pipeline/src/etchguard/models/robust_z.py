"""Model B: context robust z-score (and its ablation B-nocontext).

Per channel: z = (x - median_ctx) / max(1.4826 * MAD_ctx, floor),
floor = max(1e-6, floor_frac * tool IQR); floor_frac default 0.01, 0.1 in the B/E grids
(setpoint channels such as suppressor/beam voltage have MAD ~ 0 inside a context, 2026-11-18).
Context hierarchy (finest first): tool+stage+recipe+recipe_step, tool+recipe_step,
tool+recipe, tool.
A level is used when it has >= support_bins fit bins over >= support_runs runs; tool level is the
final fallback. Raw score S_B = mean of the top-2 channel |z|; the reported score is S_B as a robust
z per tool on the reference-calibration slice.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from etchguard.config import Config
from etchguard.models.base import EXPLAIN_COLUMNS, SCORE_COLUMNS, tail_matched_scale

LEVELS = [
    ("tool+stage+recipe+recipe_step", ["tool", "stage", "recipe", "recipe_step"]),
    ("tool+recipe_step", ["tool", "recipe_step"]),
    ("tool+recipe", ["tool", "recipe"]),
    ("tool", ["tool"]),
]
MAD_K = 1.4826


def _mad(x: pd.DataFrame | pd.core.groupby.DataFrameGroupBy):
    return x.apply(lambda d: (d - d.median()).abs().median())


class RobustZ:
    def __init__(self, channels: list[str], support_bins: int = 100, support_runs: int = 5,
                 context: bool = True, top_k: int = 2, floor_frac: float = 0.01):
        self.channels = list(channels)
        self.support_bins, self.support_runs = support_bins, support_runs
        self.context, self.top_k = context, top_k
        self.id = "B" if context else "B-nocontext"
        self.floor_frac = floor_frac
        self.params = {"support_bins": support_bins, "context": context, "floor_frac": floor_frac}
        self.levels = LEVELS if context else LEVELS[-1:]
        self.stats: dict[str, pd.DataFrame] = {}
        self.floor: pd.DataFrame | None = None
        self.calib: pd.DataFrame | None = None

    @property
    def feats(self) -> list[str]:
        return [f"{c}__med" for c in self.channels]

    # ---------------------------------------------------------------- fit
    def fit(self, ref: pd.DataFrame, cfg: Config | None = None) -> RobustZ:
        ref = ref[ref["status"] == "ok"]
        fit = ref[ref["ref_slice"] == "fit"]
        if fit.empty:
            raise ValueError("B.fit: empty fit slice")
        F = self.feats
        tool_iqr = fit.groupby("tool")[F].quantile(0.75) - fit.groupby("tool")[F].quantile(0.25)
        self.floor = np.maximum(1e-6, getattr(self, "floor_frac", 0.01) * tool_iqr)
        for name, keys in self.levels:
            g = fit.groupby(keys, sort=True)
            med = g[F].median()
            mad = g[F].apply(lambda d: (d - d.median()).abs().median())
            st = pd.concat({"med": med, "mad": mad}, axis=1)
            st[("n", "bins")] = g.size()
            st[("n", "runs")] = g["runnum"].nunique()
            st[("n", "supported")] = (st[("n", "bins")] >= self.support_bins) & (
                st[("n", "runs")] >= self.support_runs)
            self.stats[name] = st
        cal = ref[ref["ref_slice"] == "cal"]
        if cal.empty:
            cal = fit
        raw = self._raw(cal)[0]
        r = pd.DataFrame({"tool": cal["tool"].to_numpy(), "raw": raw})
        g = r.dropna().groupby("tool")["raw"]
        self.calib = pd.DataFrame({"med": g.median(), "scale": tail_matched_scale(g)})
        return self

    # ------------------------------------------------------------- helpers
    def _expected(self, bins: pd.DataFrame):
        """Per-row expected median, scale and the support level used."""
        n, C = len(bins), len(self.feats)
        med = np.full((n, C), np.nan)
        mad = np.full((n, C), np.nan)
        level = np.full(n, None, dtype=object)
        for i, (name, keys) in enumerate(self.levels):
            st = self.stats[name]
            key = bins[keys].astype({k: st.index.to_frame()[k].dtype for k in keys})
            idx = pd.MultiIndex.from_frame(key) if len(keys) > 1 else pd.Index(key[keys[0]])
            j = st.index.get_indexer(idx)
            found = j >= 0
            sup = np.zeros(n, bool)
            sup[found] = st[("n", "supported")].to_numpy()[j[found]]
            last = i == len(self.levels) - 1
            take = (level == None) & (found if last else sup)  # noqa: E711
            if take.any():
                med[take] = st["med"].to_numpy()[j[take]]
                mad[take] = st["mad"].to_numpy()[j[take]]
                level[take] = name
        floor = self.floor.reindex(bins["tool"]).to_numpy()
        scale = np.fmax(MAD_K * mad, floor)
        return med, scale, level

    def _raw(self, bins: pd.DataFrame):
        med, scale, level = self._expected(bins)
        x = bins[self.feats].to_numpy(dtype=float)
        z = (x - med) / scale
        absz = np.abs(z)
        k = min(self.top_k, absz.shape[1])
        with np.errstate(invalid="ignore"):
            top = -np.sort(-np.nan_to_num(absz, nan=-np.inf), axis=1)[:, :k]
        raw = np.where(np.isfinite(top).all(axis=1), top.mean(axis=1), np.nan)
        return raw, z, med, level

    # --------------------------------------------------------------- score
    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        raw, _, _, level = self._raw(bins)
        cal = self.calib.reindex(bins["tool"])
        s = (raw - cal["med"].to_numpy()) / cal["scale"].to_numpy()
        status = bins["status"].to_numpy(dtype=object).copy()
        unsupported = (level == None) | ~np.isfinite(s)  # noqa: E711
        status[(status == "ok") & unsupported] = "unsupported_context"
        s = np.where(status == "ok", s, np.nan)
        out = pd.DataFrame({"tool": bins["tool"].to_numpy(),
                            "decision_time": bins["decision_time"].to_numpy(),
                            "score": s, "status": status, "support_level": level},
                           index=bins.index)
        return out[SCORE_COLUMNS]

    def signed_z(self, bins: pd.DataFrame) -> pd.DataFrame:
        """Context-standardized signed z per channel (used by E, AE and Phase 6b)."""
        _, z, _, _ = self._raw(bins)
        return pd.DataFrame(z, index=bins.index, columns=self.channels)

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        _, z, med, _ = self._raw(bins)
        x = bins[self.feats].to_numpy(dtype=float)
        n, C = z.shape
        return pd.DataFrame({
            "bin": np.repeat(bins.index.to_numpy(), C),
            "variable": np.tile(self.channels, n),
            "observed": x.ravel(), "expected": med.ravel(),
            "residual": (x - med).ravel(), "signed_z": z.ravel(),
        })[EXPLAIN_COLUMNS]

    # ------------------------------------------------------------ persist
    def save(self, path) -> None:
        Path(path).write_bytes(pickle.dumps(self.__dict__))

    @classmethod
    def load(cls, path) -> RobustZ:
        obj = cls.__new__(cls)
        obj.__dict__.update(pickle.loads(Path(path).read_bytes()))
        return obj
