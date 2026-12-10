"""Common detector interface. High score = more abnormal, for every detector."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from etchguard.config import Config

STATUSES = ("ok", "insufficient_data", "insufficient_history", "unsupported_context",
            "recovery", "inactive")
SCORE_COLUMNS = ["tool", "decision_time", "score", "status", "support_level"]
EXPLAIN_COLUMNS = ["bin", "variable", "observed", "expected", "residual", "signed_z"]


@runtime_checkable
class Detector(Protocol):
    id: str

    def fit(self, ref: pd.DataFrame, cfg: Config) -> Detector:
        """Fit on presumed-normal train reference bins only (column ref_slice in {fit, cal})."""
        ...

    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        """Causal per-bin scores; columns SCORE_COLUMNS, index aligned with `bins`."""
        ...

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        """Long table with EXPLAIN_COLUMNS; `bin` is the index label in `bins`."""
        ...

    def save(self, path) -> None: ...


# ---------------------------------------------------------------------- shared helpers
import pickle  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

MAD_K = 1.4826
Z99 = 2.3263  # standard-normal 0.99 quantile
TAIL_Q = 0.99


def tail_matched_scale(g) -> pd.Series:
    """Per-group scale = max(1.4826 * MAD, (q99 - median) / 2.3263, 1e-6).

    Equals the usual robust-z scale for Gaussian scores. For heavy-tailed raw scores the MAD
    alone made one tool's calibration-slice p99 sit at z ~ 1 and another's at z ~ 6600 (real
    PHM 2018, 2026-11-18), so a pooled threshold was spent on two tools. Matching the tail puts
    every tool's calibration-slice p99 at z <= 2.33. Label-free (reference slice only)."""
    med = g.median()
    mad = g.apply(lambda x: (x - x.median()).abs().median())
    tail = (g.quantile(TAIL_Q) - med) / Z99
    return np.maximum(np.maximum(MAD_K * mad, tail), 1e-6)


class ToolCalibrator:
    """Per-tool robust z of a raw score, fitted on the reference-calibration slice, so one
    global threshold per detector is meaningful (tail-matched scale, see tail_matched_scale).
    High = more abnormal."""

    def fit(self, tools: np.ndarray, raw: np.ndarray) -> ToolCalibrator:
        df = pd.DataFrame({"tool": tools, "raw": raw}).dropna()
        g = df.groupby("tool")["raw"]
        self.table = pd.DataFrame({"med": g.median(), "scale": tail_matched_scale(g)})
        return self

    def transform(self, tools: np.ndarray, raw: np.ndarray) -> np.ndarray:
        t = self.table.reindex(tools)
        return (raw - t["med"].to_numpy()) / t["scale"].to_numpy()


def finish_scores(bins: pd.DataFrame, score: np.ndarray, level=None,
                  extra_invalid: np.ndarray | None = None, invalid_status: str =
                  "unsupported_context") -> pd.DataFrame:
    """Assemble the standard score frame: non-ok bins keep their status and get NaN scores."""
    status = bins["status"].to_numpy(dtype=object).copy()
    bad = ~np.isfinite(score)
    if extra_invalid is not None:
        bad |= extra_invalid
    status[(status == "ok") & bad] = invalid_status
    s = np.where(status == "ok", score, np.nan)
    lvl = level if level is not None else np.full(len(bins), "tool", dtype=object)
    return pd.DataFrame({"tool": bins["tool"].to_numpy(),
                         "decision_time": bins["decision_time"].to_numpy(), "score": s,
                         "status": status, "support_level": lvl}, index=bins.index)[SCORE_COLUMNS]


class PickleMixin:
    def save(self, path) -> None:
        Path(path).write_bytes(pickle.dumps(self))

    @staticmethod
    def load(path):
        return pickle.loads(Path(path).read_bytes())
