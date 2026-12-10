"""Causal windows of the last K scorable bins (inputs to AE / TL). Never sees labels.

A window ending at decision t = the last K bins with status ok, up to and including t, inside one
tool's run. A run breaks at: a partition change, a `recovery` bin (restart after a gap, FSP
transition or shutdown), or a jump of more than `max_jump` between consecutive scorable decisions.
Recipe steps may change inside a window. Short history -> insufficient_history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def run_ids(bins: pd.DataFrame, max_jump: float) -> np.ndarray:
    """Run id per bin (bins sorted by tool, decision_time); -1 for non-ok bins."""
    rid = np.full(len(bins), -1, dtype=np.int64)
    cur = 0
    prev_tool, prev_t, prev_part = None, None, None
    part = bins["partition"].astype("str").to_numpy() if "partition" in bins else \
        np.full(len(bins), "all")
    tool = bins["tool"].to_numpy()
    t = bins["decision_time"].to_numpy(dtype=float)
    st = bins["status"].to_numpy()
    broken = True
    for i in range(len(bins)):
        if tool[i] != prev_tool or part[i] != prev_part:
            broken = True
        if st[i] == "recovery":
            broken = True
        if st[i] != "ok":
            prev_tool, prev_part = tool[i], part[i]
            continue
        if not broken and prev_t is not None and t[i] - prev_t > max_jump:
            broken = True
        if broken:
            cur += 1
            broken = False
        rid[i] = cur
        prev_tool, prev_t, prev_part = tool[i], t[i], part[i]
    return rid


def window_index(bins: pd.DataFrame, K: int, max_jump: float) -> tuple[np.ndarray, np.ndarray]:
    """For each bin: row positions (into `bins`) of its K-bin window, and a validity mask.

    `bins` must be sorted by (tool, decision_time). Returns (idx[n, K], valid[n]); idx rows of
    invalid bins are filled with -1.
    """
    rid = run_ids(bins, max_jump)
    n = len(bins)
    idx = np.full((n, K), -1, dtype=np.int64)
    valid = np.zeros(n, bool)
    hist: list[int] = []
    last = None
    for i in range(n):
        if rid[i] < 0:
            continue
        if rid[i] != last:
            hist, last = [], rid[i]
        hist.append(i)
        if len(hist) >= K:
            idx[i] = hist[-K:]
            valid[i] = True
    return idx, valid
