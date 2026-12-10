"""One function per app figure / panel. Numbers come only from results/final_results.json (via
app.data.results()) or the precomputed demo assets; nothing is typed in by hand."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import data

COLORS = {"M0": "#7F7F7F", "E": "#1F77B4", "C": "#D62728", "AE": "#9467BD", "I": "#2CA02C",
          "kNN": "#FF7F0E", "B": "#8C564B"}
CHANCE = "#DDDDDD"
WINDOW = "#FFF3B0"
MAX_ALERT_SHAPES = 400
POSTHOC = "post-hoc, exploratory"
LAYOUT = {"template": "plotly_white", "font": {"size": 14},
          "margin": {"l": 60, "r": 20, "t": 60, "b": 50}}
UNMATCHED = ("background", "in_event_window")  # both count as false alarms (burden)
OUTCOME_TEXT = {"background": "false alert",
                "in_event_window": "false alert (near a shutdown, outside the warning window)",
                "censored": "not judged (too close to the end of the data)",
                "unassessable": "not judged (near an unscored shutdown)"}
LAM_MAIN = ["M0", "E", "AE"]


def _pending(x) -> bool:
    return not isinstance(x, dict) or x.get("status") in ("pending", "skipped")


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _ci(ci) -> str:
    return "" if not ci else f" (95% CI {100 * ci[0]:.0f} to {100 * ci[1]:.0f}%)"


def _message_figure(title: str, msg: str, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=msg, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                       font={"size": 16, "color": "#555555"})
    fig.update_layout(**LAYOUT, height=height, title=title,
                      xaxis={"visible": False}, yaxis={"visible": False})
    return fig


def _syn_detectors(res: dict) -> dict:
    syn = res.get("synthetic", {})
    return {} if _pending(syn) else syn.get("by_event_type", {}).get("detectors", {})


def _lam(res: dict) -> dict:
    lam = res.get("lam9600", {})
    return lam.get("results") or {} if lam.get("status") == "done" else {}


def lam_pick(lam: dict) -> str | None:
    """Detector shown on the LAM card: best of M0/E/AE by detection rate (E on ties)."""
    dets = lam.get("detectors", {})
    cand = [d for d in ["E", "M0", "AE"] if dets.get(d, {}).get("detection_rate") is not None]
    return max(cand, key=lambda d: dets[d]["detection_rate"]) if cand else None


def bins_unit(res: dict) -> str:
    """'per 1,000 bins (1 bin = W time units)', W read from the results."""
    w = res.get("phm", {}).get("protocol", {}).get("W")
    return f"per 1,000 bins (1 bin = {w:g} time units)" if w else "per 1,000 bins"


def holm_p(res: dict, det: str = "C") -> float | None:
    """Holm-corrected p (post-hoc random-timing test) for a detector on PHM test."""
    return res.get("phm", {}).get("test_all_detectors", {}).get(det, {}).get("p_holm_main")


def fmt_p(p: float | None, n_shifts: int = 2000) -> str:
    if p is None:
        return "n/a"
    return f"p < {1 / n_shifts:.4f}".rstrip("0") if p <= 0 else f"p = {p:.2f}"


def _phm_chance(ph: dict) -> dict | None:
    ch = ph.get("chance")
    return None if _pending(ch) or not ch else ch


# ------------------------------------------------------------------ Overview
def intro_md(res: dict) -> str:
    """Plain-language problem + result paragraph, with every number read from the results."""
    pr = res.get("phm", {}).get("protocol", {})
    L, H = pr.get("L"), pr.get("H")
    window = (f"{L:,.0f} to {H:,.0f} time units (roughly seconds) before" if L and H
              else "shortly before")
    s = ("**What this is.** EtchGuard asks two questions. Main: can detectors trained only on "
         "normal wafers flag faulty wafers on a real etch tool (LAM 9600)? Extension: can the same "
         f"approach warn {window} an ion-mill cooling shutdown (PHM 2018), within a fixed "
         "false-alarm budget? Planted faults (synthetic) check the pipeline.")
    tk = (res.get("takeaway") or {}).get("line") if isinstance(res.get("takeaway"), dict) else None
    if tk:
        s += f" **{tk}**"
    syn = res.get("synthetic", {})
    fr = syn.get("framing") if isinstance(syn, dict) else None
    c = _syn_detectors(res).get("C", {}).get("precursor")
    if fr and fr.get("lines"):
        s += " Planted faults: see the Synthetic card below (four lines, in order)."
    elif c:
        s += (f" On planted faults, the physics detector C caught {c['caught']} of "
              f"{c['events']} faults that leave a warning sign.")
    ph = res.get("phm", {}).get("locked")
    if ph:
        s += (f" On the PHM 2018 locked test, detector {ph.get('detector', 'C')} warned of "
              f"{ph['test_caught']} of {ph['test_events']} shutdowns.")
        ch = _phm_chance(ph)
        hp = holm_p(res, ph.get("detector", "C"))
        if ch and hp is not None and hp >= 0.05:
            s += (f" Raising alarms at random times does about as well ({_pct(ch['mean'])} on "
                  f"average; {POSTHOC}). This is consistent with normal operation producing "
                  "scores as high as the faults and with most shutdowns giving little "
                  "warning.")
        elif not ch:
            s += " The comparison with random alarm timing is still running."
    s += (" The PHM numbers come from one locked test run; later analyses are labelled "
          f"{POSTHOC}.")
    return s


def cards_md(res: dict) -> list[str]:
    """Three result cards (Synthetic, LAM 9600, PHM 2018) as Markdown."""
    syn = res.get("synthetic", {})
    c = _syn_detectors(res).get("C")
    fr = syn.get("framing") if isinstance(syn, dict) else None
    if fr and fr.get("lines"):
        # the one synthetic framing, in the same order and words as deck, report and notebook
        s_md = ("### Synthetic (planted faults)\n"
                + "\n".join(f"{i}. {x}" for i, x in enumerate(fr["lines"], 1)))
    elif not c:
        s_md = ("### Synthetic (planted faults)\n"
                + ("Run in progress; results appear here when done." if _pending(syn)
                   else "No result for detector C."))
    else:
        s_md = ("### Synthetic (planted faults)\n"
                f"**C catches {c['precursor']['caught']} of {c['precursor']['events']} faults "
                "that leave a warning sign.**\n\n"
                f"- Faults with a warning sign caught: **{c['precursor']['caught']} of "
                f"{c['precursor']['events']}** ({_pct(c['precursor']['recall'])})\n"
                f"- Sudden faults caught: {c['abrupt']['caught']} of {c['abrupt']['events']}"
                " (none expected: they give no warning)\n"
                f"- False alarms in quiet periods: "
                f"{c['background_false_alerts_per_1000_bins']:.2f} {bins_unit(res)}")
    lam_s = res.get("lam9600", {})
    lam = _lam(res)
    d = lam_pick(lam)
    if d:
        r = lam["detectors"][d]
        ds = lam.get("dataset", {})
        x = lam_s if "detectors" in lam_s else {}
        extra = ""
        if x:
            tops = [k for k, v in x["detectors"].items() if v["detected"] == r["detected"]]
            p1 = x["loeo"]["primary_no_recentering"]["pooled"][d]
            p2 = x["loeo"]["secondary_recentered"]["pooled"][d]
            s2 = (x.get("rescore_posthoc") or {}).get("detectors")
            second = ("" if not s2 else
                      f" (post-hoc second pass with changed scaling: {s2['B']['detected']} and "
                      f"{s2['kNN']['detected']}, with {s2['B']['false_alarms']} and "
                      f"{s2['kNN']['false_alarms']} false alarms)")
            extra = (f"- Best: {' and '.join(tops)}; B and kNN (added after the LAM test, "
                     f"exploratory) flag {x['detectors']['B']['detected']} and "
                     f"{x['detectors']['kNN']['detected']}" + second + "\n"
                     f"- Does not carry over to a held-out experiment ({p1['false_alarms']} of "
                     f"{p1['test_normals']} normals flagged; re-centered {p2['detected']} of "
                     f"{p2['faulty']} faults found)\n")
        l_md = ("### LAM 9600 (real etch faults)\n"
                f"**{d} flags {r['detected']} of {r['faulty']} faulty wafers.**\n\n"
                f"- Faulty wafers detected: **{r['detected']} of {r['faulty']}** "
                f"({_pct(r['detection_rate'])}){_ci(r.get('ci95'))}\n"
                f"- False alarms on normal test wafers: {_pct(r['test_false_alarm_rate'])} "
                f"({r['false_alarms']} of {r['test_normals']})\n"
                "- Alarm level set so that 5% of normal validation wafers alarm\n"
                + extra
                + (f"- Data: {ds['wafers']} wafers ({ds['normal']} normal, {ds['faulty']} "
                   "faulty), one summary per wafer" if ds else ""))
    elif lam_s.get("status") == "skipped":
        l_md = ("### LAM 9600 (real etch faults)\n**Not run in this version.**\n\n"
                + (lam_s.get("skip_reason") or ""))
    else:
        l_md = "### LAM 9600 (real etch faults)\nRun in progress; results appear here when done."
    ph = res.get("phm", {}).get("locked", {})
    if not ph:
        p_md = "### PHM 2018 (real fab data)\nResults file not built yet."
    else:
        ch = _phm_chance(ph)
        hp = holm_p(res, ph.get("detector", "C"))
        if ch is None or hp is None:
            head, chance = ("**Few shutdowns warned in time; chance comparison pending.**",
                            "- Chance level: pending")
        else:
            head = ("**Early warning is at chance level.**" if hp >= 0.05
                    else "**Above random alarm timing on test.**")
            chance = (f"- Random alarm timing would catch {_pct(ch['mean'])} on average "
                      f"(Holm-corrected {fmt_p(hp, ch.get('n_shifts', 2000))}; {POSTHOC})")
        p_md = ("### Extension: early warning, PHM 2018 (real fab data)\n" + head + "\n\n"
                f"- Shutdowns warned in time: **{ph['test_caught']} of {ph['test_events']}** "
                f"({_pct(ph['recall'])}){_ci(ph['ci95'])}\n"
                f"- False alarms: {ph['burden_per_1000']:.2f} {bins_unit(res)}; "
                f"{ph['burden_per_tool_day']:.1f} per tool per active day (post-hoc)"
                + (f", about {ph['fa_per_catch']:,.0f} per caught shutdown (post-hoc)"
                   if ph.get("fa_per_catch") else "") + "\n" + chance)
    return [s_md, l_md, p_md]


def _log_vline(fig, x, text, dash="dot"):
    """Vertical line with a label on a log x axis. Plotly reads annotation x in log10 units there,
    so add_vline(annotation_text=...) would put the label far off the plot."""
    fig.add_vline(x=x, line={"dash": dash, "color": "black"})
    fig.add_annotation(x=np.log10(x), xref="x", y=1.0, yref="paper", text=" " + text,
                       showarrow=False, xanchor="left", yanchor="top")


def value_figure(res: dict, ratio: float) -> tuple[go.Figure, str]:
    """Net value on the locked PHM test result vs the value ratio (catch / false-alarm check)."""
    ph = res.get("phm", {}).get("locked")
    if not ph:
        return _message_figure("Is it worth it?", "Results file not built yet."), ""
    tp, fa = ph["test_caught"], ph["false_alerts"]
    be = ph["break_even"]
    r = np.geomspace(1, 10_000, 200)
    fig = go.Figure(go.Scatter(x=r, y=tp * r - fa, mode="lines", name="net value",
                               line={"color": COLORS["C"], "width": 3},
                               hovertemplate="ratio %{x:,.0f}: net %{y:,.0f}<extra></extra>"))
    fig.add_hline(y=0, line={"color": "black", "width": 1})
    if be.get("range"):
        fig.add_vrect(x0=be["range"][0], x1=be["range"][1], fillcolor=CHANCE, opacity=0.5,
                      line_width=0)
    if be.get("value"):
        _log_vline(fig, be["value"], f"break-even ≈ {be['value']:,.0f}", dash="dash")
    v = tp * ratio - fa
    fig.add_trace(go.Scatter(x=[ratio], y=[v], mode="markers", marker={"size": 14,
                             "color": "black"}, name="your ratio",
                             hovertemplate="your ratio %{x:,.0f}: net %{y:,.0f}<extra></extra>"))
    fig.update_layout(**LAYOUT, height=360, showlegend=False,
                      title=("Alerting pays only if a catch is worth about "
                             f"{be['value']:,.0f} false-alarm checks" if be.get("value")
                             else "Net value of alerting"),
                      xaxis={"type": "log", "title": "value of a caught shutdown ÷ cost of "
                                                     "checking one false alarm"},
                      yaxis={"title": "net value (in false-alarm checks)"})
    verdict = "pays" if v > 0 else "doesn't pay"
    txt = (f"At {ratio:,.0f} : 1, alerting **{verdict}** on the locked test result "
           f"({tp} catches, {fa:,} false alarms → net {v:,.0f} false-alarm checks). "
           f"Grey band: range of the break-even ratio ({POSTHOC}).")
    return fig, txt


def lam_value_figure(res: dict, ratio: float, det: str = "E",
                     p: str = "0.05") -> tuple[go.Figure, str]:
    """LAM 9600 wafer-level break-even: net value per 100 wafers vs cost ratio (assumed fault
    rates; planned split)."""
    x = res.get("lam9600", {})
    if "operational" not in x:
        return value_figure(res, ratio)
    r, op = x["detectors"][det], x["operational"]["detectors"][det]["break_even_ratio"]
    det_r, fa_r = r["detection_rate"], r["test_false_alarm_rate"]
    xs = np.geomspace(0.1, 10_000, 200)
    fig = go.Figure()
    for q in op:
        pr = float(q)
        fig.add_trace(go.Scatter(x=xs, y=100 * (pr * det_r * xs - (1 - pr) * fa_r), mode="lines",
                                 name=f"{100 * pr:g}% of wafers faulty (assumed)"))
    fig.add_hline(y=0, line={"color": "black", "width": 1})
    _log_vline(fig, ratio, "your ratio", dash="dash")
    fig.update_layout(**LAYOUT, height=360, yaxis={"title": "net value per 100 wafers<br>"
                                                            "(inspections)", "range": [-20, 100]},
                      xaxis={"type": "log", "range": [-1, 4],
                             "title": "cost of a missed faulty wafer ÷ cost of "
                                      "inspecting one flagged wafer"},
                      title=f"LAM 9600, {det}: flagging pays above the break-even ratio")
    verdict = "pays" if ratio > op[p] else "doesn't pay"
    return fig, (f"At {ratio:,.0f} : 1, flagging **{verdict}** if {100 * float(p):g}% of wafers "
                 f"are faulty (assumed; break-even {op[p]:.1f}). Break-even: " + ", ".join(
                     f"{v:.1f} at {100 * float(q):g}%" for q, v in op.items())
                 + ". Planned split only; it did not carry over to a held-out experiment.")


# ------------------------------------------------------------------ Tool replay
def _lead_text(lead, outcome) -> str:
    if outcome == "matched":
        return f"{lead:,.0f}" if pd.notna(lead) else "matched"
    return OUTCOME_TEXT.get(outcome, str(outcome))


def replay(dataset: str, tool: str, det: str, t0: float | None = None,
           t1: float | None = None) -> tuple[go.Figure, str, pd.DataFrame]:
    a = data.load(dataset)
    meta, al, ev = a["meta"], a["alerts"], a["events"]
    H, L = meta["protocol"]["H"], meta["protocol"]["L"]
    tr = data.trace(dataset, tool)
    empty_tab = pd.DataFrame(columns=["start", "lead to shutdown", "fault", "top channels"])
    if tr.empty:
        return _message_figure("Tool replay", f"No data for tool {tool}.", 560), \
            f"No data for tool {tool}.", empty_tab
    lo = float(tr["decision_time"].iloc[0]) if t0 is None else t0
    hi = float(tr["decision_time"].iloc[-1]) if t1 is None else t1
    tr = tr[(tr["decision_time"] >= lo) & (tr["decision_time"] <= hi)]
    al = al[(al["tool"] == tool) & (al["detector"] == det) & (al["start"] >= lo)
            & (al["start"] <= hi)]
    ev = ev[(ev["tool"] == tool) & (ev["time"] >= lo) & (ev["time"] <= hi)]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        specs=[[{"secondary_y": True}], [{}]],
                        subplot_titles=("Cooling sensors",
                                        f"{data.DETECTOR_LABELS.get(det, det)}: score"))
    x = tr["decision_time"]
    if "pressure" in tr:
        fig.add_trace(go.Scattergl(x=x, y=tr["pressure"], name="FlowCool pressure",
                                   line={"color": "#333333", "width": 1}), 1, 1)
    if "flow" in tr:
        fig.add_trace(go.Scattergl(x=x, y=tr["flow"], name="FlowCool flow (right axis)",
                                   line={"color": "#17BECF", "width": 1}), 1, 1,
                      secondary_y=True)
    col = f"score__{det}"
    if col in tr:
        fig.add_trace(go.Scattergl(x=x, y=tr[col], name=f"{det} score",
                                   line={"color": COLORS[det], "width": 1}), 2, 1)
    thr = meta["thresholds"].get(det)
    if thr is not None and math.isfinite(thr):
        fig.add_hline(y=thr, line={"dash": "dash", "color": "black"}, row=2, col=1,
                      annotation_text="alarm threshold")
    eligible = ev["eligible"].astype(bool)
    shapes = [{"type": "rect", "xref": "x", "yref": "paper", "x0": t - H, "x1": t - L,
               "y0": 0, "y1": 1, "fillcolor": WINDOW, "opacity": 0.6, "line": {"width": 0},
               "layer": "below"} for t in ev.loc[eligible, "time"]]
    shapes += [{"type": "line", "xref": "x", "yref": "paper", "x0": t, "x1": t, "y0": 0,
                "y1": 1, "line": {"color": "black", "width": 2}} for t in ev["time"]]
    if len(al) <= MAX_ALERT_SHAPES:
        shapes += [{"type": "rect", "xref": "x", "yref": "paper", "x0": s, "x1": max(e, s + 1),
                    "y0": 0, "y1": 1, "fillcolor": COLORS[det], "opacity": 0.25,
                    "line": {"width": 0}} for s, e in zip(al["start"], al["end"], strict=True)]
    else:  # many alerts: markers instead of one shape each (keeps the plot fast)
        fig.add_trace(go.Scattergl(x=al["start"], y=[thr or 0] * len(al), mode="markers",
                                   marker={"color": COLORS[det], "size": 5},
                                   name="alert start"), 2, 1)
    fig.update_layout(**{**LAYOUT, "margin": {"l": 60, "r": 60, "t": 50, "b": 40}},
                      shapes=shapes, height=560, legend={"orientation": "h", "y": -0.14},
                      title={"text": meta.get("label", ""), "font": {"size": 13}})
    fig.update_xaxes(title_text="time (raw dataset units)", row=2, col=1)
    el = ev[eligible]
    caught = el[f"caught__{det}"] if f"caught__{det}" in el else pd.Series(dtype=object)
    warned = int(sum(bool(v) for v in caught if pd.notna(v)))
    false = int(al["outcome"].isin(UNMATCHED).sum())
    caption = (f"In this view: {len(ev)} shutdowns ({len(el)} scored), {warned} warned in time,"
               f" {false} false alerts. Yellow band: the window where a warning counts "
               f"({H:,.0f} to {L:,.0f} time units before a scored shutdown); black lines: "
               "shutdowns; shaded spans: alerts.")
    al = al.sort_values("start")
    table = pd.DataFrame({
        "start": al["start"].round(0),
        "lead to shutdown": [_lead_text(v, o) for v, o in zip(al["lead"], al["outcome"],
                                                              strict=True)],
        "fault": al["fault"].fillna(""),
        "top channels": al["top_channels"].fillna("")})
    return fig, caption, table


# ------------------------------------------------------------------ Compare
COMPARE_CHOICES = [("LAM 9600", "lam9600"), ("PHM 2018 test", "phm_test"),
                   ("PHM 2018 validation", "phm_validation"), ("Synthetic", "synthetic")]


def recall_ci_figure(res: dict, which: str = "phm_test") -> go.Figure:
    rows = []
    ylab = "recall (share of events warned in time)"
    if which.startswith("phm"):
        src = res.get("phm", {}).get("test_all_detectors" if which == "phm_test"
                                     else "validation", {})
        for d in data.DETECTORS:
            if d in src:
                r = src[d]
                ch = r.get("chance") or {}
                rows.append((d, r["recall"], r["ci95"], ch.get("mean"), ch.get("p95")))
        k = (res.get("phm", {}).get("knn_exploratory") or {}).get(
            "test" if which == "phm_test" else "validation", {})
        if "recall" in k:
            rows.append(("kNN", k["recall"], k["ci95"], k["chance"]["mean"], k["chance"]["p95"]))
        name = "PHM 2018 test" if which == "phm_test" else "PHM 2018 validation"
        have_chance = any(r[3] is not None for r in rows)
        flags = [src[d].get("above_chance") for d in data.DETECTORS if d in src]
        if not have_chance:
            title = f"{name}: recall per detector (chance band pending)"
        elif flags and not any(flags):
            title = (f"{name}: no detector clearly beats random alarm timing "
                     f"({POSTHOC} chance band)")
        else:
            title = f"{name}: recall vs random alarm timing ({POSTHOC} chance band)"
    elif which == "lam9600":
        lam = _lam(res)
        if not lam:
            st = res.get("lam9600", {})
            msg = ("Not run in this version." if st.get("status") == "skipped"
                   else "Results pending.")
            return _message_figure("LAM 9600", msg, 420)
        full = res["lam9600"].get("detectors") or lam.get("detectors", {})
        for d in data.COMPARE_DETECTORS:
            r = full.get(d)
            if r and r.get("detection_rate") is not None:
                rows.append((d, r["detection_rate"], r.get("ci95"), None, None))
        title = "LAM 9600: faulty wafers detected (5% false-alarm rule on normal wafers)"
        ylab = "share of faulty wafers detected"
    else:
        for d, v in _syn_detectors(res).items():
            if d in data.DETECTORS:
                p = v["precursor"]
                rows.append((d, p["recall"], p["ci95"], None, None))
        rows.sort(key=lambda r: data.DETECTORS.index(r[0]))
        k = (res.get("synthetic", {}).get("event_aware_sensitivity") or {}).get(
            "detectors", {}).get("kNN")
        if k:
            k = k["prereg"]
            rows.append(("kNN", k["precursor_caught"] / k["precursor_events"],
                         k["precursor_ci95"], None, None))
        if not rows:
            return _message_figure("Synthetic", "Synthetic results pending.", 420)
        title = "Synthetic: faults with a warning sign caught"
    if any(r[0] == "kNN" for r in rows):
        title += ("<br><sup>kNN: added after lock (on LAM with B: added after the LAM test), "
                  "exploratory</sup>")
    fig = go.Figure()
    for d, rec, ci, cm, cp in rows:
        if cp is not None:
            fig.add_trace(go.Bar(x=[d], y=[cp], base=0, marker_color=CHANCE, width=0.7,
                                 showlegend=False,
                                 hovertemplate="random timing, 95th percentile %{y:.3f}"
                                               "<extra></extra>"))
        if cm is not None:
            fig.add_trace(go.Scatter(x=[d], y=[cm], mode="markers", showlegend=False,
                                     marker={"symbol": "line-ew-open", "size": 30,
                                             "color": "#999999"},
                                     hovertemplate="random timing, average %{y:.3f}"
                                                   "<extra></extra>"))
        err = ({"type": "data", "symmetric": False, "array": [ci[1] - rec],
                "arrayminus": [rec - ci[0]], "color": COLORS[d]} if ci else None)
        fig.add_trace(go.Scatter(x=[d], y=[rec], mode="markers", name=d, error_y=err,
                                 marker={"size": 16, "color": COLORS[d]},
                                 hovertemplate=f"{d}: %{{y:.3f}}<extra></extra>"))
    fig.update_layout(**LAYOUT, height=420, title=title, showlegend=False,
                      xaxis={"categoryorder": "array", "categoryarray": data.COMPARE_DETECTORS},
                      yaxis={"title": ylab, "rangemode": "tozero"})
    if not which.startswith("phm"):
        fig.update_yaxes(range=[0, 1.02])
    return fig


def _stairs(env: list[dict], **kw) -> go.Scatter:
    """Best value at or below each burden (results file: *.envelope), as a step line."""
    e = pd.DataFrame(env)
    return go.Scatter(x=e["burden_per_1000_bins"].clip(lower=1e-3), y=e["best"],
                      mode="lines", line_shape="hv", **kw)


def recall_burden_figure(res: dict) -> go.Figure:
    cur = res.get("phm", {}).get("recall_burden_curves", {})
    title = (f"On PHM test, random timing catches up with C at looser budgets ({POSTHOC})<br>"
             "<sup>Random-timing lines are drawn only where they were computed</sup>")
    if _pending(cur) or not cur:
        return _message_figure("Recall vs false alarms (PHM 2018)",
                               "This post-hoc analysis is still running.", 420)
    fig = go.Figure()
    v = cur.get("validation", {}).get("C")
    if v and v.get("envelope"):
        fig.add_trace(_stairs(v["envelope"], name="C, validation",
                              line={"color": COLORS["C"], "width": 3}))
        if v.get("chance_envelope"):
            fig.add_trace(_stairs(v["chance_envelope"], name="random timing, validation",
                                  line={"color": "#999999", "dash": "dot"}))
    t = cur.get("test", {}).get("C")
    if t and t.get("envelope"):
        fig.add_trace(_stairs(t["envelope"], name="C, test",
                              line={"color": COLORS["C"], "dash": "dash"}))
        fig.add_trace(_stairs(t["chance_envelope"], name="random timing, test",
                              line={"color": "#BBBBBB", "dash": "dash"}))
        fig.add_trace(go.Scatter(x=[t["locked"]["burden"]], y=[t["locked"]["recall"]],
                                 mode="markers", marker={"size": 14, "color": "black"},
                                 name="locked result, test"))
    _log_vline(fig, data.BUDGET_PER_1000, f"budget {data.BUDGET_PER_1000:g} per 1,000 bins")
    fig.update_layout(**LAYOUT, height=420, title=title,
                      xaxis={"type": "log", "title": f"false alarms {bins_unit(res)}"},
                      yaxis={"title": "best recall at or below this burden",
                             "range": [0, 1.02]})
    return fig


def compare_table(res: dict) -> pd.DataFrame:
    sdet = _syn_detectors(res)
    syn_pending = _pending(res.get("synthetic", {}))
    test = res.get("phm", {}).get("test_all_detectors", {})
    lam_st = res.get("lam9600", {}).get("status")
    lam = _lam(res).get("detectors", {})
    rows = []
    lam_all = res.get("lam9600", {}).get("detectors") or lam
    ea = (res.get("synthetic", {}).get("event_aware_sensitivity") or {}).get("detectors", {})
    knn = (res.get("phm", {}).get("knn_exploratory") or {}).get("test", {})
    for d in data.DETECTORS:
        what, module = data.DETECTOR_INFO[d]
        s = sdet.get(d, {}).get("precursor", {})
        p = test.get(d, {})
        ac = p.get("above_chance")
        tested = p.get("p_holm_main") is not None
        lr = lam.get(d, {})
        lam_txt = (_pct(lr["detection_rate"]) if lr.get("detection_rate") is not None
                   else "not run" if lam_st == "skipped" else "n/a" if lam_st == "done"
                   else "pending")
        rows.append({"detector": d, "what it is": what, "syllabus module": module,
                     "synthetic recall": (_pct(s.get("recall")) if s
                                          else "pending" if syn_pending else "n/a"),
                     "LAM 9600 detection rate": lam_txt,
                     "PHM test caught": (f"{p['caught']}/{p['events']} ({_pct(p['recall'])})"
                                         if p else "n/a"),
                     "above chance, PHM test (post-hoc)": (
                         {True: "yes", False: "no"}.get(ac, "n/a") if tested
                         else "pending" if _pending(res.get("phm", {}).get("locked", {})
                                                     .get("chance")) else "not tested")})
    for d, module in (("B", "Module 5 (control limits)"), ("kNN", "Module 2 (distances)")):
        if d not in lam_all:
            continue
        pre = (ea.get(d) or {}).get("prereg")
        p = knn if d == "kNN" and "recall" in knn else None
        rows.append({
            "detector": d, "what it is": ("Largest robust z" if d == "B" else
                                          "Distance to normal references")
            + " (on LAM added after the LAM test, exploratory)",
            "syllabus module": module,
            "synthetic recall": (_pct(pre["precursor_caught"] / pre["precursor_events"])
                                 if pre else "n/a"),
            "LAM 9600 detection rate": _pct(lam_all[d]["detection_rate"]),
            "PHM test caught": (f"{p['caught']}/{p['events']} ({_pct(p['recall'])}), exploratory"
                                if p else "n/a"),
            "above chance, PHM test (post-hoc)": "no" if p and p["chance"]["p_ge_observed"] >= 0.05
            else "not tested"})
    return pd.DataFrame(rows)
