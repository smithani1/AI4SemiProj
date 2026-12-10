"""Persistence state machine: scored decisions -> alert episodes (shared by all detectors).

- Valid decision = status ok.
- Start: the k-th consecutive valid decision with score > threshold; start time = that decision.
- End: k consecutive valid decisions <= threshold (end time = the k-th low decision).
- Any non-valid decision, segment break (gap), context change or partition boundary resets the
  counters and closes an open alert with that reason (not "recovered").
- close_on_context=False (Gate 1 decision e): a recipe/step change is NOT a reset. Only a new run
  (segment after a data gap or shutter break; bins column `new_run`) or a partition change
  resets. Without a `new_run` column every segment change counts as a new run.
- Step-boundary pause (post-lock bug fix, 2026-11-22; close_on_context=False only): the partial
  bin at a recipe-step boundary has status `insufficient_data` (coverage below min_coverage).
  It used to close an open alert and reset the counters, so one precursor ramp crossing several
  steps became several alerts, each extra one counted as an unmatched (redundant / too-late)
  alert. Such a bin is now a pause: no decision, counters unchanged, an open alert stays open.
  Only bins whose context differs from a neighbour, with no gap / new run / partition change on
  either side, qualify. Real gaps, other invalid bins and recovery masking behave as before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ALERT_COLUMNS = ["alert_id", "tool", "partition", "start_time", "end_time", "end_reason",
                 "n_decisions", "peak_score", "recipe", "recipe_step"]
CONTEXT = ["stage", "recipe", "recipe_step"]


def _breaks(df: pd.DataFrame, close_on_context: bool) -> np.ndarray:
    """Per row (in df order): does a segment change before this row count as a reset?"""
    if close_on_context or "new_run" not in df:
        return np.ones(len(df), bool)
    return df["new_run"].fillna(True).to_numpy(dtype=bool)


def step_boundary_pause(srt: pd.DataFrame, close_on_context: bool) -> np.ndarray:
    """Rows of `srt` (sorted by tool, decision_time) that are step-boundary pauses (see module
    doc). Never any when close_on_context=True (a context change closes the alert anyway)."""
    n = len(srt)
    out = np.zeros(n, bool)
    if close_on_context or n < 3:
        return out
    tool = srt["tool"].to_numpy()
    part = (srt["partition"] if "partition" in srt else pd.Series("all", index=srt.index)) \
        .astype("str").to_numpy()
    seg = srt["segment_id"].to_numpy()
    brk = _breaks(srt, close_on_context)
    ctx = np.zeros(n - 1, bool)  # context differs between row j and j+1
    for c in CONTEXT:
        a = srt[c].astype("str").to_numpy()
        ctx |= _neq(a[1:], a[:-1])
    # reset between row j and j+1: other tool, partition change, or a gap / new run
    reset = (_neq(tool[1:], tool[:-1]) | _neq(part[1:], part[:-1])
             | (_neq(seg[1:], seg[:-1]) & brk[1:]))
    i = np.arange(1, n - 1)
    out[i] = ((srt["status"].to_numpy(dtype=object)[i] == "insufficient_data")
              & (ctx[i - 1] | ctx[i]) & ~reset[i - 1] & ~reset[i])
    return out


def run_alerts(scored: pd.DataFrame, threshold: float, persistence: int = 3,
               close_on_context: bool = True) -> pd.DataFrame:
    """`scored` needs: tool, decision_time, score, status, segment_id, stage, recipe, recipe_step;
    optional partition (default "all")."""
    df = scored.copy()
    if "partition" not in df:
        df["partition"] = "all"
    df = df.sort_values(["tool", "decision_time"], kind="stable")
    df = df[~step_boundary_pause(df, close_on_context)]
    rows = []
    for tool, g in df.groupby("tool"):
        rows.extend(_one_tool(tool, g, threshold, persistence, close_on_context))
    out = pd.DataFrame(rows, columns=ALERT_COLUMNS[1:])
    out.insert(0, "alert_id", [f"{t}@{s:.0f}" for t, s in zip(out.tool, out.start_time,
                                                                 strict=True)])
    return out


def _one_tool(tool, g, thr, k, close_on_context=True):
    t = g["decision_time"].to_numpy(dtype=float)
    s = g["score"].to_numpy(dtype=float)
    st = g["status"].to_numpy(dtype=object)
    seg = g["segment_id"].to_numpy()
    part = g["partition"].astype("str").to_numpy()
    ctx = list(zip(*(g[c].astype("str").to_numpy() for c in CONTEXT), strict=True))
    rec, step = g["recipe"].astype("str").to_numpy(), g["recipe_step"].to_numpy()
    brk = _breaks(g, close_on_context)

    alerts, open_ = [], None
    high = low = 0

    def close(end_t, reason):
        nonlocal open_
        if open_ is not None:
            alerts.append((tool, open_["part"], open_["start"], end_t, reason, open_["n"],
                           open_["peak"], open_["rec"], open_["step"]))
            open_ = None

    for i in range(len(t)):
        if i > 0:
            reason = None
            if part[i] != part[i - 1]:
                reason = "partition_boundary"
            elif close_on_context and ctx[i] != ctx[i - 1]:
                reason = "context_change"
            elif seg[i] != seg[i - 1] and brk[i]:
                reason = "gap"
            if reason:
                close(t[i - 1], reason)
                high = low = 0
        if st[i] != "ok" or not np.isfinite(s[i]):
            close(t[i], f"invalid:{st[i]}")
            high = low = 0
            continue
        if open_ is not None:
            open_["n"] += 1
            open_["peak"] = max(open_["peak"], s[i])
        if s[i] > thr:
            high, low = high + 1, 0
            if open_ is None and high >= k:
                open_ = {"start": t[i], "part": part[i], "n": 1, "peak": s[i], "rec": rec[i],
                         "step": int(step[i])}
        else:
            low, high = low + 1, 0
            if open_ is not None and low >= k:
                close(t[i], "recovered")
                low = 0
    if open_ is not None:
        close(t[-1], "data_end")
    return alerts


# --------------------------------------------------------------------------- fast equivalent path
class AlertPlan:
    """Threshold-independent structure of `run_alerts`, reused across many thresholds.

    Exactly equivalent to `run_alerts(scored, thr, persistence)` (the reference oracle; tested in
    tests/test_sweep_fast.py). Within a block of consecutive valid decisions with no reset
    (partition / context / gap / invalid row), the state machine only reacts to runs of >= k
    highs (open at the run's k-th decision) and, while open, runs of >= k lows (recovered at the
    run's k-th decision). So per threshold: find the long runs in each block, keep the ones that
    alternate starting with a high run, and close any still-open alert with the block's end
    reason. Everything is numpy; one O(n) pass per threshold.
    """

    def __init__(self, scored: pd.DataFrame, persistence: int = 3,
                 close_on_context: bool = True):
        self.k = int(persistence)
        df = scored
        part_col = (df["partition"] if "partition" in df
                    else pd.Series("all", index=df.index))
        srt = df.assign(_part=part_col).sort_values(["tool", "decision_time"], kind="stable")
        srt = srt[srt["tool"].notna()]  # groupby drops NaN tools
        srt = srt[~step_boundary_pause(srt, close_on_context)]
        n = len(srt)
        self.n = n
        tool = srt["tool"].to_numpy()
        self.tool = tool
        self.t = srt["decision_time"].to_numpy(dtype=float)
        s = srt["score"].to_numpy(dtype=float)
        st = srt["status"].to_numpy(dtype=object)
        self.st = st
        seg = srt["segment_id"].to_numpy()
        part = srt["_part"].astype("str").to_numpy()
        self.part = part
        self.rec = srt["recipe"].astype("str").to_numpy()
        self.step = srt["recipe_step"].to_numpy()
        valid = (st == "ok") & np.isfinite(s)
        new_tool = np.ones(n, bool)
        reason = np.full(n, None, dtype=object)  # reset reason at row i (vs row i-1, same tool)
        if n > 1:
            new_tool[1:] = _neq(tool[1:], tool[:-1])
            same = ~new_tool[1:]
            p_ch = _neq(part[1:], part[:-1])
            c_ch = np.zeros(n - 1, bool)
            for c in CONTEXT:
                a = srt[c].astype("str").to_numpy()
                c_ch |= _neq(a[1:], a[:-1])
            g_ch = _neq(seg[1:], seg[:-1]) & _breaks(srt, close_on_context)[1:]
            if not close_on_context:
                c_ch[:] = False
            r = np.full(n - 1, None, dtype=object)
            r[g_ch] = "gap"
            r[c_ch] = "context_change"
            r[p_ch] = "partition_boundary"
            r[~same] = None
            reason[1:] = r
        has_reason = np.array([x is not None for x in reason], bool) if n else np.zeros(0, bool)
        self.reason = reason
        # last row of each tool (for data_end)
        last_of_tool = np.ones(n, bool)
        if n > 1:
            last_of_tool[:-1] = new_tool[1:]
        # compress to valid rows
        v = np.flatnonzero(valid)
        self.v = v
        self.s = s[v]
        if v.size:
            prev_ok = np.zeros(v.size, bool)  # previous sorted row is valid, same tool, no reset
            prev_ok[1:] = (v[1:] == v[:-1] + 1)
            bstart = ~(prev_ok & ~new_tool[v] & ~has_reason[v])
        else:
            bstart = np.zeros(0, bool)
        self.bstart = bstart
        self.block = np.cumsum(bstart) - 1
        b_first = np.flatnonzero(bstart)
        b_last = np.r_[b_first[1:] - 1, v.size - 1] if v.size else np.zeros(0, int)
        # block end cause -> (end row in sorted coords, reason)
        e = v[b_last] if v.size else np.zeros(0, int)
        end_row = e.copy()
        end_reason = np.empty(len(e), dtype=object)
        for i, ei in enumerate(e):
            if last_of_tool[ei]:
                end_reason[i] = "data_end"
            elif has_reason[ei + 1]:
                end_reason[i] = reason[ei + 1]
            else:  # next row invalid, no boundary
                end_row[i] = ei + 1
                end_reason[i] = f"invalid:{st[ei + 1]}"
        self.b_last = b_last  # in compressed coords
        self.b_end_row, self.b_end_reason = end_row, end_reason

    def run(self, threshold: float) -> pd.DataFrame:
        k, m = self.k, self.v.size
        rows = []
        if m:
            high = self.s > threshold
            rs = self.bstart.copy()
            rs[1:] |= high[1:] != high[:-1]
            r_first = np.flatnonzero(rs)
            r_len = np.diff(np.r_[r_first, m])
            long_ = r_len >= k
            L = r_first[long_]
            L_high = high[L]
            L_block = self.block[L]
            first_in_block = np.ones(L.size, bool)
            first_in_block[1:] = L_block[1:] != L_block[:-1]
            prev_type = np.r_[False, L_high[:-1]]
            keep = np.where(first_in_block, L_high, L_high != prev_type)
            K = L[keep]
            K_high, K_block = L_high[keep], L_block[keep]
            hi = np.flatnonzero(K_high)
            starts = K[hi] + k - 1  # compressed coords
            nxt = hi + 1
            has_next = nxt < K.size
            has_next[has_next] = K_block[nxt[has_next]] == K_block[hi[has_next]]
            blk = K_block[hi]
            ends = np.where(has_next, K[np.minimum(nxt, K.size - 1)] + k - 1, self.b_last[blk])
            if starts.size:
                pad = np.r_[self.s, -np.inf]
                idx = np.empty(2 * starts.size, dtype=np.intp)
                idx[0::2], idx[1::2] = starts, ends + 1
                peak = np.maximum.reduceat(pad, idx)[0::2]
                srow = self.v[starts]
                erow_cnt = self.v[ends]
                end_t = np.where(has_next, self.t[erow_cnt], self.t[self.b_end_row[blk]])
                reasons = np.where(has_next, "recovered", self.b_end_reason[blk].astype(object))
                ndec = erow_cnt - srow + 1
                rows = list(zip(self.tool[srow].tolist(), self.part[srow].tolist(),
                                self.t[srow].tolist(), end_t.tolist(), reasons.tolist(),
                                ndec.tolist(), peak.tolist(), self.rec[srow].tolist(),
                                [int(x) for x in self.step[srow]], strict=True))
        out = pd.DataFrame(rows, columns=ALERT_COLUMNS[1:])
        out.insert(0, "alert_id", [f"{t}@{s:.0f}" for t, s in zip(out.tool, out.start_time,
                                                                     strict=True)])
        return out


def _neq(a, b):
    return np.asarray(a != b, dtype=bool)


def run_alerts_fast(scored: pd.DataFrame, threshold: float, persistence: int = 3,
                    close_on_context: bool = True) -> pd.DataFrame:
    """Same output as `run_alerts` (vectorised). For many thresholds build one AlertPlan."""
    if persistence < 1:
        return run_alerts(scored, threshold, persistence, close_on_context)
    return AlertPlan(scored, persistence, close_on_context).run(threshold)
