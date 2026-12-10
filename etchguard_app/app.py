"""EtchGuard app: five tabs (Overview, LAM wafers, PHM replay, Compare, Ask). Reads only
results/final_results.json and app/assets/. Public mode: ETCHGUARD_PUBLIC=1 (synthetic only,
no PHM traces, per-bin scores or fault times). The Ask tab (app/ask_tab.py) answers from
built-in templates; an opt-in toggle lets a small open model running locally on CPU rewrite the
answer, checked against the results file: no AI service, no API key.

Run:   GRADIO_SERVER_PORT=7860 .venv/bin/python app/app.py
Public: ETCHGUARD_PUBLIC=1 GRADIO_SERVER_PORT=7860 .venv/bin/python app/app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

if __package__:
    from . import ask_tab, data, lam_tab, plots
else:  # run as a script: python app/app.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app import ask_tab, data, lam_tab, plots  # noqa: E402

THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")
CSS = ".card {min-height: 220px}"
QUIET = {"api_visibility": "private"}


def ratio_of(x: float) -> float:
    """Slider position (log10) to the value ratio."""
    return float(10 ** x)


def value(x, which="lam"):
    fig = plots.lam_value_figure if which == "lam" else plots.value_figure
    return fig(data.results(), ratio_of(x))


def overview():
    res = data.results()
    s, lam, phm = plots.cards_md(res)
    return plots.intro_md(res), lam, phm, s


def tools_for(ds):
    t = data.tools(ds) if ds else []
    return gr.update(choices=t, value=t[0] if t else None)


def replay(ds, tool, det, start=0, end=100):
    """Tool replay for the chosen dataset/tool/detector over [start %, end %] of the tool's time."""
    if not ds or not tool or ds not in data.datasets() or tool not in data.tools(ds):
        return None, "Pick a dataset and a tool.", None
    start, end = sorted((float(start or 0), float(100 if end is None else end)))
    if end - start < 1:
        end = min(100.0, start + 1)
    lo, hi = data.time_span(ds, tool)
    return plots.replay(ds, tool, det or "C", lo + (hi - lo) * start / 100,
                        lo + (hi - lo) * end / 100)


def compare(which):
    return plots.recall_ci_figure(data.results(), which)


def compare_all():
    res = data.results()
    return (plots.recall_ci_figure(res, "lam9600"), plots.recall_burden_figure(res),
            plots.compare_table(res))


def warm_up(ds0, tool0) -> None:
    """Draw each figure once at startup so lazy plotly/pandas imports and asset reads do not
    land on the first user's callback (seen as a 4.8 s first /compare_all on a cold node)."""
    compare_all()
    value(2)
    overview()
    if ds0 and tool0:
        replay(ds0, tool0, "C")


def build() -> gr.Blocks:
    ds_list = data.datasets()
    ds0 = ds_list[0] if ds_list else None
    first = data.tools(ds0) if ds0 else []
    warm_up(ds0, first[0] if first else None)
    with gr.Blocks(title="EtchGuard") as demo:
        gr.Markdown("# EtchGuard: label-free fault detection for plasma etch tools, and the "
                    "limits of early warning"
                    + ("  \n_Public version: synthetic replay only; real-fab results are shown "
                       "as summary numbers._" if data.public() else ""))
        with gr.Tab("Overview"):
            intro = gr.Markdown()
            with gr.Row(equal_height=True):
                cards = [gr.Markdown(elem_classes="card") for _ in range(3)]
            gr.Markdown("### Is it worth it?\nCatching a faulty wafer or a shutdown saves money; "
                        "every false alarm costs a check. Move the slider to set how many checks "
                        "one catch is worth.")
            v_which = gr.Radio([("LAM 9600 (wafers)", "lam"), ("PHM 2018 (shutdowns)", "phm")],
                               value="lam", label="Dataset")
            ratio = gr.Slider(0, 4, value=2, step=0.05,
                              label="Value of one catch ÷ cost of checking one false "
                                    "alarm (log scale: 0 = 1, 2 = 100, 4 = 10,000)")
            v_fig = gr.Plot(show_label=False)
            v_txt = gr.Markdown()
            ratio.change(value, [ratio, v_which], [v_fig, v_txt], api_name="value")
            v_which.change(value, [ratio, v_which], [v_fig, v_txt], **QUIET)
        with gr.Tab("LAM wafers"):
            lam_loads = lam_tab.build_tab(gr, QUIET)
        with gr.Tab("PHM replay (extension)"):
            gr.Markdown("### Extension: early warning on PHM 2018 (locked test)\n"
                        "Replay one tool's sensors and a detector's score over time. "
                        "PHM test is a read-only display of the locked test result.")
            with gr.Row():
                ds = gr.Dropdown([(data.DATASET_LABELS[d], d) for d in ds_list], value=ds0,
                                 label="Dataset")
                tool = gr.Dropdown(first, value=first[0] if first else None, label="Tool",
                                   allow_custom_value=True)  # choices change per dataset
                det = gr.Dropdown([(data.DETECTOR_LABELS[d], d) for d in data.DETECTORS],
                                  value="C", label="Detector")
            with gr.Row():
                start = gr.Slider(0, 100, value=0, step=1, label="From (% of the tool's time)")
                end = gr.Slider(0, 100, value=100, step=1, label="To (% of the tool's time)")
            r_fig = gr.Plot(show_label=False)
            r_cap = gr.Markdown()
            r_tab = gr.Dataframe(label="Alerts in view", interactive=False, wrap=True,
                                 max_height=320)
            gr.Markdown("Top channels: the sensors that deviated most when the alert started. "
                        "They are associated with the alert, not shown to cause it.")
            inputs, outputs = [ds, tool, det, start, end], [r_fig, r_cap, r_tab]
            # Named endpoint first: later unnamed events reuse the function name otherwise.
            redraw = gr.Button("Redraw", size="sm")
            redraw.click(replay, inputs, outputs, api_name="replay")
            ds.change(tools_for, [ds], [tool], api_name="tools").then(
                replay, inputs, outputs, **QUIET)
            for c in (tool, det):
                c.input(replay, inputs, outputs, **QUIET)
            for c in (start, end):
                c.release(replay, inputs, outputs, **QUIET)
        with gr.Tab("Compare"):
            which = gr.Radio(plots.COMPARE_CHOICES, value="lam9600", label="Dataset")
            c_fig = gr.Plot(show_label=False)
            which.change(compare, [which], [c_fig], api_name="compare")
            gr.Markdown("Dots: share of events (or faulty wafers) caught, with 95% interval. "
                        "Grey bar: what random alarm timing reaches (95th percentile); "
                        "grey dash: its average. "
                        f"Burden = false alarms {plots.bins_unit(data.results())}. Random-"
                        "timing bands and above-chance tests are post-hoc, exploratory.")
            rb_fig = gr.Plot(show_label=False)
            c_tab = gr.Dataframe(interactive=False, wrap=True, label="Detectors")
        with gr.Tab("Ask"):
            ask_tab.build_tab(gr, QUIET)
        demo.load(overview, None, [intro, *cards], api_name="overview")
        demo.load(value, [ratio, v_which], [v_fig, v_txt], **QUIET)
        demo.load(compare_all, None, [c_fig, rb_fig, c_tab], api_name="compare_all")
        for fn, ins, outs, name in lam_loads:
            demo.load(fn, ins, outs, api_name=name)
        demo.load(replay, inputs, outputs, **QUIET)
    return demo


def launch(**kw):
    return build().launch(theme=THEME, css=CSS, **kw)


if __name__ == "__main__":
    launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"))
