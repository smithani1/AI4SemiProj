"""LAM wafers tab. Aggregates come from the results file (both modes); per-wafer scores come from
app/assets/local/lam9600/wafers.csv and are refused in public mode."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import data, plots

LDETS = ["M0", "B", "E", "AE", "kNN"]
LABELS = {"M0": "M0: per-feature limits", "B": "B: robust z (added after the LAM test)",
          "E": "E: PCA (T², SPE)", "AE": "AE: dense autoencoder",
          "kNN": "kNN: distance to normal wafers (added after the LAM test)"}


def lam(res) -> dict:
    x = res.get("lam9600", {})
    return x if "detectors" in x else {}


def wafers() -> pd.DataFrame | None:
    if data.public():
        return None
    p = data.ASSETS / "local" / "lam9600" / "wafers.csv"
    return pd.read_csv(p) if p.exists() else None


def wafer_ids() -> list[str]:
    t = wafers()
    if t is None:
        return []
    t = t[t["split"] == "test"]
    faulty = t[t["label"] != "normal"]["wafer_id"].tolist()
    return faulty + t[t["label"] == "normal"]["wafer_id"].tolist()


def table(res) -> pd.DataFrame:
    x = lam(res)
    rows = []
    for d, r in (x.get("detectors") or {}).items():
        op = x["operational"]["detectors"][d]
        rows.append({"detector": d, "faulty wafers caught": f"{r['detected']}/{r['faulty']}",
                     "95% CI": plots._ci(r["ci95"]).strip(" ()").removeprefix("95% CI "),
                     "normals flagged": f"{r['false_alarms']}/{r['test_normals']}",
                     "FA per 100 normal": round(op["false_alarms_per_100_normal"], 1),
                     "status": r["label"]})
    rs = x.get("rescore_posthoc") or {}
    for d, r in (rs.get("detectors") or {}).items():
        rows.append({"detector": f"{d}, second pass",
                     "faulty wafers caught": f"{r['detected']}/{r['faulty']}",
                     "95% CI": plots._ci(r["ci95"]).strip(" ()").removeprefix("95% CI "),
                     "normals flagged": f"{r['false_alarms']}/{r['test_normals']}",
                     "FA per 100 normal": round(100 * r["test_false_alarm_rate"], 1),
                     "status": rs["label"]})
    return pd.DataFrame(rows)


def detection_figure(res) -> go.Figure:
    det = lam(res).get("detectors")
    if not det:
        return plots._message_figure("LAM 9600", "Results pending.")
    fig = go.Figure()
    for key, ci, name, op in (("detection_rate", "ci95", "faulty wafers detected", 1.0),
                              ("test_false_alarm_rate", "test_false_alarm_ci95",
                               "normal wafers flagged", 0.35)):
        v = [det[d][key] for d in LDETS]
        fig.add_trace(go.Bar(
            x=LDETS, y=v, name=name, opacity=op, marker_color=[plots.COLORS[d] for d in LDETS],
            error_y={"type": "data", "symmetric": False,
                     "array": [det[d][ci][1] - y for d, y in zip(LDETS, v, strict=True)],
                     "arrayminus": [y - det[d][ci][0] for d, y in zip(LDETS, v, strict=True)]}))
    fig.update_layout(**plots.LAYOUT, height=400, barmode="group", yaxis={"range": [0, 1.05]},
                      title="LAM 9600 test: detection and false alarms, declared pass "
                            "(B, kNN: added after the LAM test, exploratory)")
    return fig


def fault_figure(res) -> go.Figure:
    det = lam(res).get("detectors")
    if not det:
        return plots._message_figure("LAM 9600", "Results pending.")
    faults = sorted(det["E"]["per_fault"], reverse=True)
    z = [[det[d]["per_fault"][f]["detected"] / det[d]["per_fault"][f]["n"] for d in LDETS]
         for f in faults]
    fig = go.Figure(go.Heatmap(z=z, x=LDETS, y=faults, colorscale="Blues", zmin=0, zmax=1,
                               showscale=False,
                               hovertemplate="%{y}, %{x}: share caught %{z:.2f}<extra></extra>"))
    fig.update_layout(**plots.LAYOUT, height=560, title="Induced faults: dark = caught")
    fig.update_yaxes(type="category")
    return fig


def attribution_figure(res) -> go.Figure:
    at = lam(res).get("attribution")
    if not at:
        return plots._message_figure("Attribution", "Results pending.")
    ds = ["E", "kNN"]
    fig = go.Figure()
    for key, name, op in (("top1_match", "faulted sensor first", 1.0),
                          ("top3_match", "in the top three", 0.5)):
        fig.add_trace(go.Bar(x=ds, y=[at[d][key] / max(1, at[d]["flagged"]) for d in ds],
                             name=name, opacity=op,
                             text=[f"{at[d][key]}/{at[d]['flagged']}" for d in ds],
                             marker_color=[plots.COLORS[d] for d in ds]))
    fig.update_layout(**plots.LAYOUT, height=400, barmode="group", yaxis={"range": [0, 1.05]},
                      title="Attribution on flagged faulty wafers<br>"
                            "<sup>Post-hoc, exploratory; kNN added after the LAM test. "
                            "TCP and RF faults match any sensor of the family</sup>")
    return fig


def scores_figure(det: str) -> go.Figure:
    t = wafers()
    if t is None:
        return plots._message_figure("Wafer scores", "Per-wafer scores are local only.")
    det = det if det in LDETS else "E"
    thr = lam(data.results())["detectors"][det]["threshold"]
    t = t[t["split"] == "test"]
    rng = np.random.default_rng(0)
    fig = go.Figure()
    for i, (name, sel, c) in enumerate((("normal", t["label"] == "normal", "#7F7F7F"),
                                        ("faulty", t["label"] != "normal", "#D62728"))):
        g = t[sel]
        fig.add_trace(go.Scatter(x=i + rng.uniform(-0.2, 0.2, len(g)), y=g[f"score_{det}"],
                                 mode="markers", name=name,
                                 marker={"size": 11, "color": c, "opacity": 0.75},
                                 text=g["wafer_id"] + " " + g["fault_name"].fillna(""),
                                 hovertemplate="%{text}: %{y:.3g}<extra></extra>"))
    fig.add_hline(y=thr, line={"dash": "dash", "color": "black"}, annotation_text="threshold")
    fig.update_layout(**plots.LAYOUT, height=420, title=f"Test wafer scores, {det}",
                      xaxis={"tickvals": [0, 1], "ticktext": ["normal", "faulty"]},
                      yaxis={"type": "log", "title": "score (log)"})
    return fig


def wafer(det: str, wafer_id: str):
    t = wafers()
    if t is None:
        return plots._message_figure("Wafer", "Per-wafer data is local only."), ""
    r = t[t["wafer_id"] == wafer_id]
    if not len(r) or det not in LDETS:
        return plots._message_figure("Wafer", "Pick a wafer and a detector."), ""
    r = r.iloc[0]
    top = json.loads(r[f"top5_{det}"])
    fig = go.Figure(go.Bar(x=list(top.values())[::-1], y=list(top)[::-1], orientation="h",
                           marker_color=plots.COLORS[det]))
    fig.update_layout(**plots.LAYOUT, height=340,
                      title=f"{wafer_id}: top five sensors by contribution, {det}")
    lab = "normal" if r["label"] == "normal" else f"faulty ({r['fault_name']})"
    return fig, (f"**{wafer_id}**, experiment {r['experiment']}: {lab}. {det} score "
                 f"{r[f'score_{det}']:.3g}; {'flagged' if r[f'alarm_{det}'] else 'not flagged'}. "
                 "Contributions are associated with the score, not shown to cause it.")


def redraw(det, wafer_id):
    return (scores_figure(det), *wafer(det, wafer_id))


def note_md(res) -> str:
    x = lam(res)
    if not x:
        return ""
    lo = x["loeo"]
    a = lo["primary_no_recentering"]["pooled"]["E"]
    b = lo["secondary_recentered"]["pooled"]["E"]
    return (f"{x['wafer_level_caveat']} Held-out experiment (robustness analysis, added after the "
            f"LAM test): without re-centering E flags {a['false_alarms']} of {a['test_normals']} "
            f"normal wafers; re-centered it finds {b['detected']} of {b['faulty']} faulty wafers."
            + (" The figures show the declared pass; the table adds the post-hoc second pass of B "
               "and kNN with changed scaling, run after the first result was seen. It is not the "
               "declared result." if (x.get("rescore_posthoc") or {}).get("detectors") else ""))


def build_tab(gr, quiet) -> list:
    """Returns the (function, inputs, outputs) triples the app runs on load."""
    res = data.results()
    gr.Markdown("Wafer-level fault detection on real etch wafers: is this wafer faulty? Trained "
                "on normal wafers only.")
    d_fig, tab = gr.Plot(show_label=False), gr.Dataframe(interactive=False, wrap=True,
                                                        label="LAM 9600 test")
    with gr.Row():
        f_fig, a_fig = gr.Plot(show_label=False), gr.Plot(show_label=False)
    gr.Markdown(note_md(res))

    def load():
        r = data.results()
        return detection_figure(r), table(r), fault_figure(r), attribution_figure(r)

    load.__name__ = "lam_overview"
    outs = [(load, None, [d_fig, tab, f_fig, a_fig], "lam_overview")]
    ids = wafer_ids()
    if ids:  # local mode only
        with gr.Row():
            det = gr.Dropdown([(LABELS[d], d) for d in LDETS], value="E", label="Detector")
            wid = gr.Dropdown(ids, value=ids[0], label="Wafer (faulty first)")
        s_fig = gr.Plot(show_label=False)
        w_fig, w_md = gr.Plot(show_label=False), gr.Markdown()
        for c in (det, wid):
            c.input(redraw, [det, wid], [s_fig, w_fig, w_md], **quiet)
        outs.append((redraw, [det, wid], [s_fig, w_fig, w_md], "lam_wafer"))
    return outs
