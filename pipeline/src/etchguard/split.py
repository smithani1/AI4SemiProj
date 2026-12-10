"""Partitions, presumed-normal reference and event eligibility. Labels are allowed here.

Phase 1 provides `smoke_split` (per tool, by time). Phase 3 replaces it with the per-tool
chronological episode split (60/20/20, whole episodes, purge G) and keeps the same outputs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etchguard.config import Config


def apply_event_recovery(bins: pd.DataFrame, episodes: pd.DataFrame, R: float) -> pd.DataFrame:
    """Mark bins starting in [event, event + R) as `recovery` (label-derived recovery mask)."""
    out = bins.copy()
    st = out["status"].to_numpy(dtype=object).copy()
    for tool, ge in episodes.groupby("tool"):
        m = (out["tool"] == tool).to_numpy()
        bs = out["bin_start"].to_numpy()
        for t in ge["time"].to_numpy(dtype=float):
            st[m & (bs >= t) & (bs < t + R)] = "recovery"
    out["status"] = st
    return out


def smoke_split(bins: pd.DataFrame, episodes: pd.DataFrame, cfg: Config):
    """Return (bins with `partition` and `ref_slice`, per-tool partition bounds).

    partition: train (before cutoff - G), purge ([cutoff - G, cutoff)), validation (>= cutoff).
    ref_slice: fit / cal for presumed-normal train bins (status ok, outside [ev - G, ev + R]),
    split 80/20 by time per tool; None elsewhere.
    """
    p = cfg.protocol
    out = bins.copy()
    part = np.full(len(out), "validation", dtype=object)
    ref = np.full(len(out), None, dtype=object)
    bounds = {}
    for tool, g in out.groupby("tool"):
        t0, t1 = float(g["bin_start"].min()), float(g["decision_time"].max())
        cut = t0 + cfg.smoke.train_fraction * (t1 - t0)
        bounds[tool] = {"train": (t0, cut - p.G), "validation": (cut, t1)}
        ix = g.index.to_numpy()
        dt = g["decision_time"].to_numpy()
        part[ix[dt < cut]] = "purge"
        part[ix[dt < cut - p.G]] = "train"
        normal = (g["status"].to_numpy() == "ok") & (part[ix] == "train")
        for e in episodes.loc[episodes["tool"] == tool, "time"].to_numpy(dtype=float):
            normal &= ~((dt >= e - p.G) & (g["bin_start"].to_numpy() <= e + p.R))
        rix = ix[normal]
        order = rix[np.argsort(dt[normal], kind="stable")]
        n_fit = int(round(0.8 * len(order)))
        ref[order[:n_fit]] = "fit"
        ref[order[n_fit:]] = "cal"
    out["partition"] = part
    out["ref_slice"] = ref
    return out, bounds


def event_eligibility(episodes: pd.DataFrame, bins: pd.DataFrame, bounds: dict,
                      cfg: Config, min_coverage: float | None = None) -> pd.DataFrame:
    """Add partition, eligible and reason to episodes.

    Eligible if: no base reason from events.py; [ev - H, ev) inside one partition; does not overlap
    the previous episode's recovery; and >= min_coverage of the window's bins are scorable.
    """
    p = cfg.protocol
    min_cov = p.event_min_coverage if min_coverage is None else min_coverage
    ep = episodes.sort_values(["tool", "time"]).copy()
    parts, reasons, covs = [], [], []
    prev: dict[str, float] = {}
    for e in ep.itertuples():
        reason = e.ineligible_reason if isinstance(e.ineligible_reason, str) else None
        b = bounds.get(e.tool, {})
        pname = next((k for k, (a, z) in b.items() if a <= e.time <= z), "none")
        cov = np.nan
        if reason is None:
            if pname == "none":
                reason = "outside_partitions"
            elif e.time - p.H < b[pname][0]:
                reason = "window_crosses_boundary"
            elif e.tool in prev and prev[e.tool] + p.R > e.time - p.H:
                reason = "window_overlaps_prior"
            else:
                g = bins[(bins["tool"] == e.tool) & (bins["decision_time"] > e.time - p.H)
                         & (bins["decision_time"] <= e.time)]
                cov = float((g["status"] == "ok").sum() * p.W / p.H)
                if cov < min_cov:
                    reason = "low_window_coverage"
        prev[e.tool] = e.time
        parts.append(pname)
        reasons.append(reason)
        covs.append(cov)
    ep["partition"] = parts
    ep["window_coverage"] = covs
    ep["reason"] = pd.Series(reasons, index=ep.index, dtype="object")
    ep["eligible"] = ep["reason"].isna()
    return ep.reset_index(drop=True)


# ------------------------------------------------------------------ Phase 3: episode split
COMPLETE_EXCLUDE = {"before_sensor_start", "after_sensor_end", "no_sensor_data"}


def episode_bounds(episodes: pd.DataFrame, spans: dict[str, tuple[float, float]],
                   min_episodes: int = 5) -> dict:
    """Per tool, chronological split of whole shutdown episodes.

    Tools with >= min_episodes complete episodes: first ~60% train, next ~20% validation, last
    ~20% test (>= 1 each in validation and test). Boundaries sit halfway between the last episode
    of one partition and the first of the next, so whole episodes (precursor, event, recovery)
    stay inside one partition. Other tools form a train-only pool (never evaluated).
    """
    out = {}
    for tool, (t0, t1) in sorted(spans.items()):
        e = episodes[(episodes["tool"] == tool) & (episodes["time"] >= t0) &
                     (episodes["time"] <= t1)].sort_values("time")
        times = e["time"].to_numpy(dtype=float)
        n = len(times)
        if n < min_episodes:
            out[tool] = {"role": "train_pool", "n_episodes": n,
                         "partitions": {"train": (t0, t1)}}
            continue
        n_val = max(1, int(round(0.2 * n)))
        n_test = max(1, int(round(0.2 * n)))
        n_train = n - n_val - n_test
        b1 = (times[n_train - 1] + times[n_train]) / 2
        b2 = (times[n_train + n_val - 1] + times[n_train + n_val]) / 2
        out[tool] = {"role": "evaluated", "n_episodes": n,
                     "counts": {"train": n_train, "validation": n_val, "test": n_test},
                     "partitions": {"train": (t0, b1), "validation": (b1, b2), "test": (b2, t1)}}
    return out


def assign_partitions(bins: pd.DataFrame, bounds: dict, episodes: pd.DataFrame,
                      cfg: Config) -> pd.DataFrame:
    """Add partition (train / purge / validation / test) and ref_slice (fit / cal / None).

    - purge: the last G of train before the validation boundary;
    - bins straddling a boundary are marked insufficient_data (state resets at boundaries);
    - reference = train bins with status ok outside [ev - G, ev + R] of every episode; per tool,
      earlier 80% by time = fit, later 20% = reference-calibration.
    """
    p = cfg.protocol
    out = bins.copy()
    part = np.full(len(out), None, dtype=object)
    st = out["status"].to_numpy(dtype=object).copy()
    ref = np.full(len(out), None, dtype=object)
    for tool, g in out.groupby("tool"):
        b = bounds.get(tool)
        if b is None:
            continue
        ix = g.index.to_numpy()
        dt, bs = g["decision_time"].to_numpy(), g["bin_start"].to_numpy()
        for name, (a, z) in b["partitions"].items():
            m = (dt > a) & (dt <= z) if name != "train" else (dt <= z)
            part[ix[m]] = name
            straddle = m & (bs < a) & (name != "train")
            st[ix[straddle]] = "insufficient_data"
        if b["role"] == "evaluated":
            b1 = b["partitions"]["train"][1]
            part[ix[(dt <= b1) & (dt > b1 - p.G)]] = "purge"
        normal = (st[ix] == "ok") & (part[ix] == "train")
        for e in episodes.loc[episodes["tool"] == tool, "time"].to_numpy(dtype=float):
            normal &= ~((dt >= e - p.G) & (bs <= e + p.R))
        rix = ix[normal]
        order = rix[np.argsort(dt[normal], kind="stable")]
        n_fit = int(round(0.8 * len(order)))
        ref[order[:n_fit]] = "fit"
        ref[order[n_fit:]] = "cal"
    out["partition"], out["status"], out["ref_slice"] = part, st, ref
    return out


def flat_bounds(bounds: dict) -> dict:
    """{tool: {partition: (start, end)}} in the shape event_eligibility expects."""
    return {t: dict(b["partitions"]) for t, b in bounds.items()}


def split_manifest(bounds: dict, episodes: pd.DataFrame, bins: pd.DataFrame | None = None) -> dict:
    eps = []
    for e in episodes.itertuples():
        eps.append({"episode_id": e.episode_id, "tool": e.tool, "time": float(e.time),
                    "fault_types": e.fault_types,
                    "partition": getattr(e, "partition", None),
                    "eligible": bool(getattr(e, "eligible", False)),
                    "reason": getattr(e, "reason", None) if isinstance(getattr(e, "reason", None),
                                                                       str) else None})
    exposure = {}
    if bins is not None and "partition" in bins:
        exposure = (bins[bins["status"] == "ok"].groupby(["tool", "partition"]).size()
                    .unstack(fill_value=0).to_dict(orient="index"))
    return {
        "tools": {t: {k: v for k, v in b.items()} for t, b in bounds.items()},
        "train_pool_tools": [t for t, b in bounds.items() if b["role"] == "train_pool"],
        "episodes": eps,
        "scorable_bins_by_partition": exposure,
    }
