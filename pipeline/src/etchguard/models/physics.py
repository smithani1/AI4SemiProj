"""C: physics-informed hybrid residual on the flow-pressure relationship (Module 10).

Prior (a hypothesis, not a fact): P = p0_step + s * k * Q**n, k > 0, 1 <= n <= 2, sign s estimated
on train-normal data. Variants, all fit per tool on the reference fit slice:
  C-ridge  : ridge (alpha 1) on standardized flow + step one-hot (data-only)
  C-phys   : constrained power law via scipy.optimize.least_squares + step offsets
  C-hybrid : C-phys + HistGradientBoostingRegressor on its residual (flow, extra channels, step),
             with monotonic_cst keeping the flow direction
Variant choice is label-free: lowest robust residual scale on the reference-calibration slice.
Score = max(S_B, robust z of the pressure residual), calibrated per tool.
Contexts with flow IQR ~ 0 fall back: if a whole tool has no flow variation, C = B (flagged).

Z-normalised flow (the real PHM 2018 export: means ~0, sd ~1, flow often <= 0). The power law
needs Q > 0, so the physical variants fit on a shifted flow Q' = Q + q_off. q_off is computed per
tool from the FIT slice only, stored in the model, and applied identically at score time (causal):
  q_off = 0                                  if min(Q_fit) > 0 (raw units: model unchanged)
  q_off = -min(Q_fit) + sd(Q_fit)            otherwise (smallest fit flow sits 1 sd above zero)
Scored flow below the shifted origin is clipped to a tiny positive value (finite, never NaN).
Interpretation of n after the shift: on raw units n is the flow exponent of the prior (1 laminar,
2 turbulent). On normalised data the true zero of flow is unknown (it was removed with the mean),
and the fitted exponent depends on the arbitrary origin q_off. n is then only a CURVATURE
parameter of P vs flow in sd units over the observed range (n = 1: linear, n -> 2: convex in the
direction of `sign`); it is not the physical exponent, is not comparable across tools with
different q_off, and must not be reported as evidence for laminar/turbulent flow. H2 (C beats B)
still tests whether a monotone flow -> pressure residual adds warning; it no longer tests the
physical exponent prior. `q_offsets` / `fit_status` record per tool which case applied.
Pressure only enters linearly (offset + k * ...), so its normalisation only rescales k / offsets.

Robustness: a variant whose fit raises or yields non-finite parameters / predictions is dropped
for that tool with an explicit status in `fit_status[tool][variant]`; if no variant is valid the
tool falls back to C = B (added to `fallback`, status "fallback:..."). Develop never crashes on C.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from etchguard.models.base import (
    EXPLAIN_COLUMNS,
    MAD_K,
    PickleMixin,
    ToolCalibrator,
    finish_scores,
)
from etchguard.models.robust_z import RobustZ

Q, P = "FLOWCOOLFLOWRATE__med", "FLOWCOOLPRESSURE__med"
VARIANTS = ("C-ridge", "C-phys", "C-hybrid")


def _mad(x):
    x = x[np.isfinite(x)]
    return MAD_K * np.median(np.abs(x - np.median(x))) if x.size else np.nan


class _ToolModel:
    def __init__(self, variant, extra, seed=42):
        self.variant, self.extra, self.seed = variant, extra, seed

    def _steps(self, df):
        return df["recipe_step"].to_numpy()

    def fit(self, df):
        q, p = df[Q].to_numpy(float), df[P].to_numpy(float)
        self.steps = np.sort(df["recipe_step"].unique())
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.corrcoef(q, p)[0, 1] if len(q) > 1 else np.nan
        self.sign = float(np.sign(r)) if np.isfinite(r) and r != 0 else 1.0
        self.q_mu, self.q_sd = q.mean(), q.std() or 1.0
        # positive-flow shift for the power law, from this (fit) slice only; 0 on raw units
        self.q_off = 0.0 if q.min() > 0 else float(-q.min() + self.q_sd)
        self.q_scale = float(np.mean(q + self.q_off))  # > 0 by construction
        if self.variant == "C-ridge":
            self.lin = Ridge(alpha=1.0).fit(self._lin_X(df), p)
        else:
            S = len(self.steps)
            sidx = np.searchsorted(self.steps, self._steps(df))
            qs = (q + self.q_off) / self.q_scale  # > 0; scaled for conditioning

            def resid(th):
                k, n = th[0], th[1]
                return th[2 + sidx] + self.sign * k * qs**n - p

            x0 = np.r_[np.ptp(p) or 1.0, 1.5, np.full(S, p.mean())]
            lb = np.r_[1e-9, 1.0, np.full(S, -np.inf)]
            ub = np.r_[np.inf, 2.0, np.full(S, np.inf)]
            self.theta = least_squares(resid, x0, bounds=(lb, ub)).x
            if not np.all(np.isfinite(self.theta)):
                raise ValueError("power-law fit gave non-finite parameters")
            if self.variant == "C-hybrid":
                X = self._hgb_X(df)
                cst = [self.sign] + [0] * (X.shape[1] - 1)
                self.hgb = HistGradientBoostingRegressor(
                    max_depth=4, max_iter=200, learning_rate=0.05, monotonic_cst=cst,
                    random_state=self.seed).fit(X, p - self._phys(df))
        return self

    @property
    def exponent(self):
        """Fitted n. Physical flow exponent only if `exponent_is_physical` (no flow shift);
        otherwise a curvature parameter relative to the fit-slice origin (module docstring)."""
        return float(self.theta[1]) if hasattr(self, "theta") else None

    @property
    def exponent_is_physical(self):
        return getattr(self, "q_off", 0.0) == 0.0

    def _lin_X(self, df):
        oh = (self._steps(df)[:, None] == self.steps[None, :]).astype(float)
        return np.c_[(df[Q].to_numpy(float) - self.q_mu) / self.q_sd, oh]

    def _hgb_X(self, df):
        return np.c_[df[Q].to_numpy(float), df[self.extra].to_numpy(float),
                     df["recipe_step"].to_numpy(float)]

    def _phys(self, df):
        sidx = np.searchsorted(self.steps, self._steps(df))
        known = (sidx < len(self.steps)) & (self.steps[np.clip(sidx, 0, len(self.steps) - 1)]
                                            == self._steps(df))
        off = np.where(known, self.theta[2 + np.clip(sidx, 0, len(self.steps) - 1)],
                       self.theta[2:].mean())
        q_off = getattr(self, "q_off", 0.0)  # models pickled before the shift existed
        q_scale = getattr(self, "q_scale", self.q_mu)
        qs = np.clip(df[Q].to_numpy(float) + q_off, 1e-9, None) / q_scale
        return off + self.sign * self.theta[0] * qs ** self.theta[1]

    def predict(self, df):
        if self.variant == "C-ridge":
            return self.lin.predict(self._lin_X(df))
        y = self._phys(df)
        if self.variant == "C-hybrid":
            y = y + self.hgb.predict(self._hgb_X(df))
        return y


def _fit_candidate(variant, extra, g, gc):
    """Fit one variant; (model, "ok") or (None, "invalid:<reason>") -- never raises on bad data."""
    try:
        with np.errstate(all="ignore"):
            m = _ToolModel(variant, extra).fit(g)
            pf = m.predict(g)
            pc = m.predict(gc) if len(gc) else np.zeros(0)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
        return None, f"invalid:{type(e).__name__}: {e}"[:200]
    if not (np.isfinite(pf).all() and np.isfinite(pc).all()):
        return None, "invalid:non-finite predictions"
    return m, "ok"


class PhysicsResidual(PickleMixin):
    id = "C"

    def __init__(self, channels, variant: str | None = None, support_bins: int = 100,
                 support_runs: int = 5, min_flow_iqr: float = 1e-6):
        self.channels = list(channels)
        self.extra = [f"{c}__med" for c in channels if c not in ("FLOWCOOLFLOWRATE",
                                                                  "FLOWCOOLPRESSURE")]
        self.forced = variant
        self.params = {"variant": variant or "label-free"}
        self.min_flow_iqr = min_flow_iqr
        self.b = RobustZ(channels, support_bins, support_runs)

    def fit(self, ref: pd.DataFrame, cfg=None) -> PhysicsResidual:
        ref = ref[ref["status"] == "ok"]
        self.b.fit(ref, cfg)
        fit = ref[ref["ref_slice"] == "fit"].dropna(subset=[Q, P])
        cal = ref[ref["ref_slice"] == "cal"].dropna(subset=[Q, P])
        self.models, self.choice, self.res_stats, self.fallback = {}, {}, {}, []
        self.variant_scales, self.fit_status, self.q_offsets = {}, {}, {}
        for tool, g in fit.groupby("tool"):
            if np.subtract(*np.quantile(g[Q], [0.75, 0.25])) < self.min_flow_iqr:
                self.fallback.append(tool)
                self.fit_status[tool] = {"tool": "fallback:no_flow_variation"}
                continue
            gc = cal[cal["tool"] == tool]
            cands, status = {}, {}
            for v in ([self.forced] if self.forced else VARIANTS):
                cands[v], status[v] = _fit_candidate(v, self.extra, g, gc)
            cands = {v: m for v, m in cands.items() if m is not None}
            if not cands:
                self.fallback.append(tool)
                self.fit_status[tool] = {**status, "tool": "fallback:no_valid_variant"}
                continue
            self.fit_status[tool] = status
            self.q_offsets[tool] = float(next(iter(cands.values())).q_off)
            scales = {v: _mad(gc[P].to_numpy() - m.predict(gc)) if len(gc) else np.inf
                      for v, m in cands.items()}
            scales = {v: (x if np.isfinite(x) else np.inf) for v, x in scales.items()}
            v = min(scales, key=scales.get)
            self.choice[tool], self.models[tool] = v, cands[v]
            self.variant_scales[tool] = {k: float(x) for k, x in scales.items()}
            r = g[P].to_numpy() - cands[v].predict(g)
            self.res_stats[tool] = (float(np.median(r)), max(_mad(r), 1e-6))
        self.cal = ToolCalibrator().fit(cal["tool"].to_numpy(), self._raw(cal)[0])
        return self

    def _resid(self, bins):
        r = np.full(len(bins), np.nan)
        pred = np.full(len(bins), np.nan)
        rz = np.full(len(bins), np.nan)
        tools = bins["tool"].to_numpy()
        for tool, m in self.models.items():
            ix = np.flatnonzero(tools == tool)
            if not ix.size:
                continue
            sub = bins.iloc[ix]
            ok = sub[[Q, P]].notna().all(axis=1).to_numpy()
            yhat = np.full(len(sub), np.nan)
            if ok.any():
                yhat[ok] = m.predict(sub[ok])
            pred[ix] = yhat
            r[ix] = sub[P].to_numpy(float) - yhat
            med, sc = self.res_stats[tool]
            rz[ix] = (r[ix] - med) / sc
        return r, pred, rz

    def _raw(self, bins):
        sb = self.b._raw(bins)[0]
        _, _, rz = self._resid(bins)
        raw = np.where(np.isfinite(rz), np.fmax(sb, np.abs(rz)), sb)  # fallback tools: S_B
        return raw, rz

    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        raw, rz = self._raw(bins)
        base = self.b.score(bins)
        lvl = base["support_level"].to_numpy(dtype=object).copy()
        lvl[~np.isfinite(rz)] = "B-fallback"
        s = self.cal.transform(bins["tool"].to_numpy(), raw)
        return finish_scores(bins.assign(status=base["status"]), s, lvl)

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        ex = self.b.explain(bins)
        r, pred, rz = self._resid(bins)
        rel = pd.DataFrame({"bin": bins.index, "variable": "PRESSURE_vs_FLOW_RESIDUAL",
                            "observed": bins[P].to_numpy(float), "expected": pred,
                            "residual": r, "signed_z": rz})
        return pd.concat([rel, ex], ignore_index=True)[EXPLAIN_COLUMNS]
