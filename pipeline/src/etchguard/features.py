"""Causal bins over active segments (batch version; the incremental version is Phase 3).

Segment = contiguous rows with the same tool, stage, recipe, recipe_step, no gap > gap_factor*delta
and the active mask true. Bins of width W are laid on a grid starting at each segment start;
decision time = bin end. A bin only uses rows with time < decision time, so features are causal.
This module never sees labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from etchguard.config import Config

CONTEXT = ["stage", "recipe", "recipe_step"]
PRESSURE = "FLOWCOOLPRESSURE"


def feature_columns(channels: list[str]) -> list[str]:
    return [f"{c}__med" for c in channels] + [f"{c}__iqr" for c in channels] + [f"{PRESSURE}__dlt"]


def _segment(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    p = cfg.protocol
    t = df["time"].to_numpy(dtype=float)
    fsp = df[cfg.active_mask.column].to_numpy(dtype=float)
    # A row is active only with the shutter at the active value AND a full recipe context:
    # a row with no stage/recipe/recipe_step cannot be put in a context bin (real PHM 2018 has
    # one such active row, 02M02). NaN shutter -> inactive as before.
    ctx_ok = df[CONTEXT].notna().all(axis=1).to_numpy()
    active = (fsp == cfg.active_mask.value) & ctx_ok
    gap = np.concatenate([[True], np.diff(t) > p.gap_factor * p.delta])
    ctx_change = np.zeros(len(df), bool)
    for c in CONTEXT:
        v = df[c].astype("str").to_numpy()
        ctx_change[1:] |= v[1:] != v[:-1]
    prev_active = np.concatenate([[False], active[:-1]])
    start = active & (gap | ctx_change | ~prev_active)
    seg = np.where(active, np.cumsum(start), -1)
    new_run = active & (gap | ~prev_active)  # after a gap, or FSP transition into active
    # Recovery masking: every_restart = after a gap OR a shutter transition into active;
    # gap_only = after a data gap only (protocol.recovery_rule, Gate 1 decision c).
    restart = active & gap if p.recovery_rule == "gap_only" else new_run
    return df.assign(_t=t, _active=active, _seg=seg, _restart=restart, _new_run=new_run)


def compute_bins(sensors: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Bins for one or more tools. Sensor columns as in the PHM schema."""
    parts = [_bins_one_tool(g.sort_values("time", kind="stable"), cfg)
             for _, g in sensors.groupby("Tool", sort=True)]
    return pd.concat(parts, ignore_index=True)


def _bins_one_tool(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    p = cfg.protocol
    W = p.W
    chans = cfg.channels.all
    df = _segment(df.reset_index(drop=True), cfg)
    restarts = df.loc[df["_restart"], "_t"].to_numpy()
    a = df[df["_active"]].copy()
    seg_start = a.groupby("_seg")["_t"].transform("min")
    a["_bin"] = np.floor((a["_t"] - seg_start) / W).astype(int)
    a["_bin_start"] = seg_start + a["_bin"] * W
    g = a.groupby(["_seg", "_bin"], sort=True)

    out = g.agg(
        tool=("Tool", "first"), stage=("stage", "first"), recipe=("recipe", "first"),
        recipe_step=("recipe_step", "first"), runnum=("runnum", "first"),
        bin_start=("_bin_start", "first"), n_rows=("_t", "size"),
        new_run=("_new_run", "first"),
    )
    med = g[chans].median()
    q75, q25 = g[chans].quantile(0.75), g[chans].quantile(0.25)
    for c in chans:
        out[f"{c}__med"] = med[c]
        out[f"{c}__iqr"] = q75[c] - q25[c]
    out[f"{PRESSURE}__dlt"] = g[PRESSURE].last() - g[PRESSURE].first()
    out = out.reset_index().rename(columns={"_seg": "segment_id", "_bin": "bin_index"})
    out["decision_time"] = out["bin_start"] + W
    out["coverage"] = out["n_rows"] / (W / p.delta)

    core_ok = np.all(np.isfinite(out[[f"{c}__med" for c in cfg.channels.core]].to_numpy()), axis=1)
    status = np.where((out["coverage"] >= p.min_coverage) & core_ok, "ok", "insufficient_data")
    last_restart_ix = np.searchsorted(restarts, out["bin_start"].to_numpy(), side="right") - 1
    last_restart = np.where(last_restart_ix >= 0,
                            restarts[np.clip(last_restart_ix, 0, None)], -np.inf)
    in_recovery = out["bin_start"].to_numpy() < last_restart + p.R
    out["status"] = np.where(in_recovery, "recovery", status)
    for c in ["tool", "stage", "recipe"]:
        out[c] = out[c].astype("str")
    out["recipe_step"] = out["recipe_step"].astype("int64")
    # new_run: first bin of a segment that starts after a gap / shutter break (not a pure
    # context change). Alerts use it when protocol.close_on_context is false.
    out["new_run"] = out["new_run"].astype(bool) & (out["bin_index"] == 0)
    return out.sort_values(["decision_time", "segment_id"], kind="stable").reset_index(drop=True)


# ----------------------------------------------------------------------------- incremental
class StreamingBinner:
    """Row-by-row binner for one tool; emits the same bins as `compute_bins` (a live
    deployment would feed it rows from the FDC/historian export). Call `push(row)` for each
    row in time order; it returns the bins closed by that row. Call `flush()` at the end."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        p = cfg.protocol
        self.W, self.delta, self.gap = p.W, p.delta, p.gap_factor * p.delta
        self.R, self.min_cov = p.R, p.min_coverage
        self.gap_only = p.recovery_rule == "gap_only"
        self.chans = cfg.channels.all
        self.core = cfg.channels.core
        self.prev_t = None
        self.prev_active = False
        self.prev_ctx = None
        self.seg = 0
        self.seg_start = None
        self.last_restart = -np.inf
        self.cur = None  # (bin_index, list of rows)
        self.seg_new_run = False

    def _close(self):
        if self.cur is None:
            return []
        k, rows = self.cur
        self.cur = None
        X = np.array([[r[c] for c in self.chans] for r in rows], dtype=float)
        out = {"segment_id": self.seg, "bin_index": k}
        first = rows[0]
        out.update(tool=str(first["Tool"]), stage=str(first["stage"]), recipe=str(first["recipe"]),
                   recipe_step=int(first["recipe_step"]))
        rn = [r["runnum"] for r in rows if pd.notna(r["runnum"])]
        out["runnum"] = rn[0] if rn else np.nan
        bs = self.seg_start + k * self.W
        out["bin_start"], out["n_rows"] = bs, len(rows)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                med = np.nanmedian(X, axis=0)
                q75, q25 = np.nanquantile(X, 0.75, axis=0), np.nanquantile(X, 0.25, axis=0)
        for j, c in enumerate(self.chans):
            out[f"{c}__med"] = med[j]
        for j, c in enumerate(self.chans):
            out[f"{c}__iqr"] = q75[j] - q25[j]
        pcol = X[:, self.chans.index(PRESSURE)]
        fin = pcol[np.isfinite(pcol)]
        out[f"{PRESSURE}__dlt"] = fin[-1] - fin[0] if fin.size else np.nan
        out["new_run"] = bool(self.seg_new_run and k == 0)
        out["decision_time"] = bs + self.W
        out["coverage"] = len(rows) / (self.W / self.delta)
        core_ok = all(np.isfinite(out[f"{c}__med"]) for c in self.core)
        status = "ok" if (out["coverage"] >= self.min_cov and core_ok) else "insufficient_data"
        out["status"] = "recovery" if bs < self.last_restart + self.R else status
        return [out]

    def push(self, row: dict) -> list[dict]:
        t = float(row["time"])
        fsp = row[self.cfg.active_mask.column]
        active = bool(pd.notna(fsp) and float(fsp) == self.cfg.active_mask.value
                      and all(pd.notna(row[c]) for c in CONTEXT))  # same rule as _segment
        gap = self.prev_t is None or (t - self.prev_t) > self.gap
        ctx = tuple(str(row[c]) for c in CONTEXT)
        ctx_change = self.prev_ctx is not None and ctx != self.prev_ctx
        emitted = []
        if active:
            start = gap or ctx_change or not self.prev_active
            if start:
                emitted += self._close()
                self.seg += 1
                self.seg_start = t
                self.seg_new_run = bool(gap or not self.prev_active)
                if gap or (not self.prev_active and not self.gap_only):
                    self.last_restart = t
            k = int(np.floor((t - self.seg_start) / self.W))
            if self.cur is not None and self.cur[0] != k:
                emitted += self._close()
            if self.cur is None:
                self.cur = (k, [])
            self.cur[1].append(row)
        else:
            emitted += self._close()
        self.prev_t, self.prev_active, self.prev_ctx = t, active, ctx
        return emitted

    def flush(self) -> list[dict]:
        return self._close()


def compute_bins_stream(sensors: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Incremental path over a DataFrame (for equality tests and replay)."""
    parts = []
    for _, g in sensors.groupby("Tool", sort=True):
        sb = StreamingBinner(cfg)
        rows = []
        for r in g.sort_values("time", kind="stable").to_dict("records"):
            rows += sb.push(r)
        rows += sb.flush()
        parts.append(pd.DataFrame(rows))
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["decision_time", "segment_id"], kind="stable").reset_index(drop=True)
