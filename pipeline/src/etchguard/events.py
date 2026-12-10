"""Fault rows -> deduplicated events -> shutdown episodes, with eligibility reasons.

This module handles labels. Only split/, calibrate/, evaluate/ and models/supervised.py may
import it (enforced by tests/test_leakage.py).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from etchguard.synthetic import canonical_fault_names

EPISODE_COLUMNS = ["episode_id", "tool", "time", "fault_types", "n_types", "n_rows",
                   "ineligible_reason", "fault_time", "silence"]


def read_fault_files(files: Sequence[str | Path]) -> pd.DataFrame:
    """Read fault CSVs; keep the actual header but normalise the tool key to `tool`."""
    parts = []
    for f in files:
        df = pd.read_csv(f, dtype={"fault_name": "str", "Tool": "str"})
        if "Tool" not in df.columns:
            raise ValueError(f"{f}: fault file has no Tool column (header: {list(df.columns)})")
        parts.append(df.rename(columns={"Tool": "tool"}))
    out = pd.concat(parts, ignore_index=True)
    out["time"] = out["time"].astype("float64")
    out["fault_name"] = canonical_fault_names(out["fault_name"])
    return out[["time", "fault_name", "tool"]]


def _cluster(times: np.ndarray, gap: float) -> np.ndarray:
    """Cluster ids for sorted times: new cluster when the step to the previous is >= gap."""
    if times.size == 0:
        return np.zeros(0, dtype=int)
    return np.concatenate([[0], np.cumsum(np.diff(times) >= gap)])


def build_episodes(
    faults: pd.DataFrame,
    sensor_times: Mapping[str, np.ndarray] | None,
    *,
    merge_gap: float,
    cotime_gap: float,
    delta: float,
    gap_factor: float = 5,
    R: float = 0.0,
    anchor: str = "fault",
    H: float = np.inf,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (episodes, counts).

    1. drop exact duplicate rows;
    2. merge rows of the same (tool, fault_name) closer than merge_gap -> event at earliest time;
    3. merge events of any type within cotime_gap -> one episode keeping all type tags;
    4. mark ineligible: before sensor start, after sensor end, inside a gap, overlapping the
       previous episode's recovery window [prev, prev + R].
    """
    raw = faults.copy()
    dedup = raw.drop_duplicates().sort_values(["tool", "fault_name", "time"], kind="stable")
    dedup["event_cluster"] = 0
    ev_parts = []
    for (tool, name), g in dedup.groupby(["tool", "fault_name"], sort=True):
        cid = _cluster(g["time"].to_numpy(), merge_gap)
        agg = g.assign(c=cid).groupby("c").agg(time=("time", "min"), n_rows=("time", "size"))
        agg["tool"], agg["fault_name"] = tool, name
        ev_parts.append(agg.reset_index(drop=True))
    events = (pd.concat(ev_parts, ignore_index=True) if ev_parts
              else pd.DataFrame(columns=["time", "n_rows", "tool", "fault_name"]))

    ep_parts = []
    for tool, g in events.sort_values(["tool", "time"], kind="stable").groupby("tool", sort=True):
        times = g["time"].to_numpy()
        # chain: an event joins the episode if within cotime_gap of the episode's previous event
        cid = _cluster(times, cotime_gap + 1e-9)
        g = g.assign(c=cid)
        agg = g.groupby("c").agg(
            time=("time", "min"),
            fault_types=("fault_name", lambda s: "|".join(sorted(set(s)))),
            n_types=("fault_name", "nunique"),
            n_rows=("n_rows", "sum"),
        )
        agg["tool"] = tool
        ep_parts.append(agg.reset_index(drop=True))
    eps = pd.concat(ep_parts, ignore_index=True) if ep_parts else pd.DataFrame(
        columns=["time", "fault_types", "n_types", "n_rows", "tool"])
    eps = eps.sort_values(["tool", "time"], kind="stable").reset_index(drop=True)

    eps["ineligible_reason"] = pd.Series([None] * len(eps), dtype="object")
    eps["fault_time"] = eps["time"].astype("float64")
    eps["silence"] = np.nan
    if sensor_times is not None:
        eps = mark_sensor_reasons(eps, sensor_times, delta=delta, gap_factor=gap_factor, R=R,
                                  anchor=anchor, H=H)
    eps["episode_id"] = [f"{t}#{k:03d}" for t, k in
                         zip(eps["tool"], eps.groupby("tool").cumcount(), strict=True)]

    counts = (
        raw.groupby(["tool", "fault_name"]).size().rename("raw_rows").to_frame()
        .join(dedup.groupby(["tool", "fault_name"]).size().rename("dedup_rows"))
        .join(events.groupby(["tool", "fault_name"]).size().rename("merged_events"))
        .fillna(0).astype(int).reset_index()
    )
    return eps[EPISODE_COLUMNS], counts


def mark_sensor_reasons(eps: pd.DataFrame, sensor_times: Mapping[str, np.ndarray], *,
                        delta: float, gap_factor: float = 5, R: float = 0.0,
                        anchor: str = "fault", H: float = np.inf) -> pd.DataFrame:
    """Ineligible reasons that need sensor rows: before/after sensor range, inside a gap,
    overlapping the previous episode's recovery. Tools missing from sensor_times are skipped.

    `fault_time` keeps the fault-file time and `silence` = fault_time - last sensor row at or
    before it. anchor="fault": an event with silence > gap_factor*delta is `inside_gap`.
    anchor="last_row" (Gate 1 decision f): such an event is re-anchored at its last sensor row
    (`time` := that row's time, so the precursor window, matching and lead use it) when
    silence <= H, else `silence_exceeds_H`. Events with short silence keep time = fault_time.
    Idempotent: always recomputed from fault_time.
    """
    eps = eps.copy()
    if "fault_time" not in eps or eps["fault_time"].isna().all():
        eps["fault_time"] = eps["time"].astype("float64")
    eps["time"] = eps["fault_time"].astype("float64")
    eps = eps.sort_values(["tool", "time"], kind="stable")
    reasons, times, silences = [], [], []
    prev_time: dict[str, float] = {}
    for row in eps.itertuples():
        st = sensor_times.get(row.tool)
        reason = None
        t_anchor, silence = float(row.time), np.nan
        if st is None:
            reason = getattr(row, "ineligible_reason", None)
        elif len(st) == 0:
            reason = "no_sensor_data"
        elif row.time < st[0]:
            reason = "before_sensor_start"
        elif row.time > st[-1] + gap_factor * delta:
            reason = "after_sensor_end"
        else:
            i = np.searchsorted(st, row.time, side="right") - 1  # last row at or before event
            silence = float(row.time - st[i])
            if silence > gap_factor * delta:
                if anchor == "last_row" and silence <= H:
                    t_anchor = float(st[i])
                elif anchor == "last_row":
                    reason = "silence_exceeds_H"
                else:
                    reason = "inside_gap"
        p = prev_time.get(row.tool)
        if reason is None and p is not None and t_anchor <= p + R:
            reason = "overlaps_prior_recovery"
        prev_time[row.tool] = t_anchor
        reasons.append(reason)
        times.append(t_anchor)
        silences.append(silence)
    eps["ineligible_reason"] = pd.Series(reasons, index=eps.index, dtype="object")
    eps["time"] = np.asarray(times, dtype="float64")
    eps["silence"] = np.asarray(silences, dtype="float64")
    return eps
