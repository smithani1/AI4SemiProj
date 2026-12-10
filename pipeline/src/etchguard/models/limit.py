"""M0: pressure-limit baseline. Score = |robust z| of the FLOWCOOLPRESSURE bin median per tool
(two-sided: both "dropped below" and "too high" are limit alarms), calibrated per tool."""

from __future__ import annotations

import numpy as np
import pandas as pd

from etchguard.models.base import EXPLAIN_COLUMNS, MAD_K, PickleMixin, ToolCalibrator, finish_scores

COL = "FLOWCOOLPRESSURE__med"


class PressureLimit(PickleMixin):
    id = "M0"

    def __init__(self, **_):
        self.params = {}

    def fit(self, ref: pd.DataFrame, cfg=None) -> PressureLimit:
        ref = ref[ref["status"] == "ok"]
        fit = ref[ref["ref_slice"] == "fit"]
        g = fit.groupby("tool")[COL]
        self.center = g.median()
        mad = g.apply(lambda x: (x - x.median()).abs().median())
        iqr = g.quantile(0.75) - g.quantile(0.25)
        self.scale = np.maximum(MAD_K * mad, np.maximum(1e-6, 0.01 * iqr))
        cal = ref[ref["ref_slice"] == "cal"]
        self.cal = ToolCalibrator().fit(cal["tool"].to_numpy(), self._raw(cal))
        return self

    def _raw(self, bins):
        c = self.center.reindex(bins["tool"]).to_numpy()
        s = self.scale.reindex(bins["tool"]).to_numpy()
        return np.abs(bins[COL].to_numpy(dtype=float) - c) / s

    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        raw = self._raw(bins)
        return finish_scores(bins, self.cal.transform(bins["tool"].to_numpy(), raw))

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        c = self.center.reindex(bins["tool"]).to_numpy()
        s = self.scale.reindex(bins["tool"]).to_numpy()
        x = bins[COL].to_numpy(dtype=float)
        return pd.DataFrame({"bin": bins.index, "variable": "FLOWCOOLPRESSURE", "observed": x,
                             "expected": c, "residual": x - c, "signed_z": (x - c) / s})[
            EXPLAIN_COLUMNS]
