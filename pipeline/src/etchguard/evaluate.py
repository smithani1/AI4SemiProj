"""Event-level evaluation: one-to-one matching, censoring, burden, occupancy, lead buckets.

Matching: alert starts, in time order, go to the earliest unmatched eligible event with
L <= event_time - alert_start <= H. Only the start counts: an alert that began before the horizon
does not become a detection by staying active into it. No point adjustment anywhere.

Unmatched alerts are classified (first rule that applies):
  unassessable   start in [ev - H, ev + R] of an ineligible event
  in_event_window start in [ev - H, ev + R] of an eligible event; subtypes:
                   too_late  (0 <= lead < L), redundant (event already matched), other
  censored       start > partition_end - H (less than H follow-up)
  background     everything else
Unmatched evaluable = in_event_window + background (both count toward burden).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvalParams:
    L: float
    H: float
    R: float
    W: float
    safe_stop: float = 1800
    lot_boundary: float = 3600
    close_on_context: bool = True


def lead_bucket(lead: float, p: EvalParams) -> str:
    if lead < p.L:
        return "too_late"
    if lead > p.H:
        return "too_early"
    if lead < p.safe_stop:
        return "safe_stop"
    if lead < p.lot_boundary:
        return "lot_boundary"
    return "planned_stop"


def match(alerts: pd.DataFrame, episodes: pd.DataFrame, p: EvalParams,
          partition_end: dict[str, float]):
    """Return (alerts with `outcome`, `subtype`, `matched_episode`, `lead`), (episodes with
    `outcome`, `lead`, `bucket`, `matched_alert`). Numpy per tool; semantics in module doc."""
    al = alerts.sort_values(["tool", "start_time"], kind="stable").reset_index(drop=True).copy()
    ep = episodes.reset_index(drop=True).copy()
    ep["eligible"] = ep["eligible"].astype(bool)
    n_a, n_e = len(al), len(ep)
    a_out = np.full(n_a, None, dtype=object)
    a_sub = np.full(n_a, None, dtype=object)
    a_ep = np.full(n_a, None, dtype=object)
    a_lead = np.full(n_a, np.nan)
    e_out = np.full(n_e, "missed", dtype=object)
    e_lead = np.full(n_e, np.nan)
    e_bucket = np.full(n_e, "missed", dtype=object)
    e_alert = np.full(n_e, None, dtype=object)
    a_tool = al["tool"].to_numpy()
    a_start = al["start_time"].to_numpy(dtype=float)
    e_tool, e_time = ep["tool"].to_numpy(), ep["time"].to_numpy(dtype=float)
    e_elig = ep["eligible"].to_numpy()
    for tool in np.unique(a_tool):
        ai = np.flatnonzero(a_tool == tool)
        ei = np.flatnonzero(e_tool == tool)
        ei = ei[np.argsort(e_time[ei], kind="stable")]
        el, inel = ei[e_elig[ei]], ei[~e_elig[ei]]
        used = np.zeros(n_e, bool)
        for i in ai:  # alerts already sorted by start
            s = a_start[i]
            lead = e_time[el] - s
            cand = el[(lead >= p.L) & (lead <= p.H) & ~used[el]]
            if cand.size:
                j = cand[0]
                used[j] = True
                lv = float(e_time[j] - s)
                a_out[i], a_ep[i], a_lead[i] = "matched", ep.at[j, "episode_id"], lv
                e_out[j], e_lead[j], e_bucket[j] = "detected", lv, lead_bucket(lv, p)
                e_alert[j] = al.at[i, "alert_id"]
        pend = partition_end.get(tool, np.inf)
        for i in ai:
            if a_out[i] == "matched":
                continue
            s = a_start[i]
            if inel.size and ((s >= e_time[inel] - p.H) & (s <= e_time[inel] + p.R)).any():
                a_out[i] = "unassessable"
                continue
            win = el[(s >= e_time[el] - p.H) & (s <= e_time[el] + p.R)]
            if win.size:
                j = win[0]
                lead = e_time[j] - s
                if 0 <= lead < p.L:
                    a_sub[i] = "too_late"
                elif e_out[j] == "detected" and lead > 0:
                    a_sub[i] = "redundant"
                else:
                    a_sub[i] = "other"
                a_out[i] = "in_event_window"
                continue
            a_out[i] = "censored" if s > pend - p.H else "background"
    for j in np.flatnonzero(e_elig & (e_out == "missed")):
        m = a_tool == e_tool[j]
        d = e_time[j] - a_start[m]
        if ((d >= 0) & (d < p.L)).any():
            e_bucket[j] = "too_late"
    e_out[~e_elig] = "ineligible"
    e_bucket[~e_elig] = "ineligible"
    al["outcome"], al["subtype"], al["matched_episode"], al["lead"] = a_out, a_sub, a_ep, a_lead
    ep["outcome"], ep["lead"], ep["bucket"], ep["matched_alert"] = e_out, e_lead, e_bucket, e_alert
    return al, ep


def occupancy(scored: pd.DataFrame, alerts: pd.DataFrame, episodes: pd.DataFrame,
              p: EvalParams) -> dict:
    """Share of scorable decisions inside an alert; overall and in background exposure."""
    ok = scored[scored["status"] == "ok"]
    in_alert = np.zeros(len(ok), bool)
    background = np.ones(len(ok), bool)
    t = ok["decision_time"].to_numpy()
    tools = ok["tool"].to_numpy()
    for a in alerts.itertuples():
        in_alert |= (tools == a.tool) & (t >= a.start_time) & (t <= a.end_time)
    for e in episodes.itertuples():
        background &= ~((tools == e.tool) & (t >= e.time - p.H) & (t <= e.time + p.R))
    n, nb = len(ok), int(background.sum())
    return {
        "scorable_bins": n,
        "background_bins": nb,
        "occupancy": float(in_alert.mean()) if n else float("nan"),
        "background_occupancy": float(in_alert[background].mean()) if nb else float("nan"),
    }


def metrics(al: pd.DataFrame, ep: pd.DataFrame, occ: dict, p: EvalParams) -> dict:
    elig = ep[ep["eligible"]]
    det = elig[elig["outcome"] == "detected"]
    counts = al["outcome"].value_counts().to_dict()
    n_matched = counts.get("matched", 0)
    unmatched_eval = counts.get("in_event_window", 0) + counts.get("background", 0)
    evaluable = n_matched + unmatched_eval
    nbins = occ["scorable_bins"]
    leads = det["lead"].to_numpy(dtype=float)
    tool_days = nbins * p.W / 86_400
    types = sorted({t for ft in elig["fault_types"] for t in ft.split("|")})
    per_type = {}
    for t in types:
        m = elig["fault_types"].str.split("|").apply(lambda xs, t=t: t in xs)
        per_type[t] = {"eligible": int(m.sum()),
                       "detected": int((elig.loc[m, "outcome"] == "detected").sum())}
    bucket_order = ["safe_stop", "lot_boundary", "planned_stop", "too_late", "missed"]
    return {
        "events": {"total": int(len(ep)), "eligible": int(len(elig)), "detected": int(len(det)),
                   "ineligible": int((~ep["eligible"]).sum())},
        "recall": float(len(det) / len(elig)) if len(elig) else float("nan"),
        "lead": {"median": float(np.median(leads)) if leads.size else None,
                 "q25": float(np.quantile(leads, 0.25)) if leads.size else None,
                 "q75": float(np.quantile(leads, 0.75)) if leads.size else None,
                 "all": sorted(leads.tolist())},
        "lead_buckets": {b: int((elig["bucket"] == b).sum()) for b in bucket_order},
        "alerts": {
            "total": int(len(al)), "matched": int(n_matched),
            "unmatched_evaluable": int(unmatched_eval),
            "in_event_window": int(counts.get("in_event_window", 0)),
            "redundant": int((al["subtype"] == "redundant").sum()),
            "too_late": int((al["subtype"] == "too_late").sum()),
            "background": int(counts.get("background", 0)),
            "censored": int(counts.get("censored", 0)),
            "unassessable": int(counts.get("unassessable", 0)),
        },
        "precision": float(n_matched / evaluable) if evaluable else float("nan"),
        "burden_per_1000_bins": float(unmatched_eval / nbins * 1000) if nbins else float("nan"),
        "burden_per_tool_day": float(unmatched_eval / tool_days) if tool_days else float("nan"),
        "background_false_rate_per_1000_bins": (
            float(counts.get("background", 0) / occ["background_bins"] * 1000)
            if occ["background_bins"] else float("nan")),
        **{k: occ[k] for k in ("occupancy", "background_occupancy", "scorable_bins")},
        "per_fault_type": per_type,
    }
