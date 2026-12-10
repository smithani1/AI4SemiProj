"""Ask tab: the EtchGuard assistant (assistant work order, section 4).

Router -> one read-only tool -> answer -> number check (src/etchguard/agent/assistant.py).
Default: the deterministic assistant (keyword router + template answers built from the tool
facts). Opt-in toggle: answers rewritten by a small open model running locally on CPU
(llama-cpp-python, GGUF file from config/agent_local.yaml) and checked so that every number is from
the tool facts; when an answer fails the check twice, the template answer is used. The bake-off
(RUNLOG.md, 2026-11-26) found no model that met every acceptance criterion.
No API key, no network call at answer time. The model loads lazily on the first question; the
rest of the app never waits for it.

"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

from etchguard.agent import templates
from etchguard.agent.assistant import Assistant
from etchguard.agent.local_llm import LocalLLM, load_config

from . import data

EXAMPLES = templates.EXAMPLES
NO_MODEL = "Local model unavailable, using the built-in assistant."
_GEN_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def llm() -> LocalLLM | None:
    if os.environ.get("ETCHGUARD_AGENT_MODEL", "").lower() in ("off", "none", "0"):
        return None
    return LocalLLM(load_config())


@lru_cache(maxsize=1)
def _legacy():
    """Bundle tools for live PHM tool status and dataset counts (local mode only)."""
    if data.public():
        return None
    from etchguard.agent.tools import Session, Tools
    from etchguard.bundleset import BundleSet
    from etchguard.config import ROOT
    from etchguard.config import load_config as eg_config

    cfg = eg_config(str(ROOT / "config/default.yaml"))
    lock = json.loads((cfg.protocol_dir / "protocol.lock").read_text())
    bs = BundleSet(ROOT / "outputs" / lock["develop_run"], cfg.path("outputs"), cfg.protocol_dir)
    return Tools(bs, Session(detector=bs.winner() or "C"))


def model_default() -> bool:
    m = llm()
    return m is not None and m.cfg.get("default_mode") == "model"


def footer() -> str:
    m = llm()
    if m is not None and m.available():
        return (f"_Default: built-in assistant (template answers). With the toggle on, answers "
                f"are written by {m.name} running locally on CPU and checked. Numbers come only "
                "from the project results file._")
    return ("_Built-in assistant (template answers); the local model is not installed here. "
            "Numbers come only from the project results file._")


def _assistant(last: dict | None, use_model: bool = False) -> Assistant:
    a = Assistant(data.results(), assets=data, legacy=None if data.public() else _legacy,
                  public=data.public(), llm=llm() if use_model else None)
    a.last = dict(last or {})
    return a


def _sources(out: dict) -> str:
    if not out.get("tool"):
        return "No tool was needed for this answer."
    how = {"model": "local model, checked", "template": "built-in template"}.get(
        out.get("mode"), out.get("mode"))
    return (f"tool `{out['tool']}` with args `{json.dumps(out['args'])}`; answer: {how}.\n\n"
            "```json\n" + json.dumps(out["facts"], indent=1, default=str) + "\n```")


def ask(msg, history, last=None, use_model=None):
    """Generator for the chat: yields (textbox, history, last). Streams model tokens; the final
    message is the checked answer plus a collapsed 'Sources' message."""
    msg = (msg or "").strip()
    history = list(history or [])
    if not msg:
        yield "", history, last
        return
    history = history + [{"role": "user", "content": msg}]
    use_model = model_default() if use_model is None else bool(use_model)
    m = llm() if use_model else None
    if m is not None and m.available() and m._llm is None:
        yield "", history + [{"role": "assistant", "content": "Loading model…"}], last
        try:
            m.load()
        except RuntimeError:
            pass
    a = _assistant(last, use_model)
    out = {}
    with _GEN_LOCK:
        for out in a.ask_stream(msg):
            if not out.get("final"):
                yield "", history + [{"role": "assistant", "content": out["text"]}], last
    text = out.get("text", "")
    if use_model and (m is None or not m.available()) and out.get("kind") == "tool":
        text += f"\n\n_{NO_MODEL}_"
    history = history + [
        {"role": "assistant", "content": text},
        {"role": "assistant", "content": _sources(out),
         "metadata": {"title": "Sources", "status": "done"}}]
    yield "", history, a.last


def _example(q: str):
    def run(history, last, use_model):
        yield from ask(q, history, last, use_model)
    return run


def build_tab(gr, quiet: dict):
    gr.Markdown("Ask about the detectors, datasets and results. Every number in an answer comes "
                "from the results file; open **Sources** under an answer to see the facts used.")
    chat = gr.Chatbot(height=430, label="EtchGuard assistant")
    state = gr.State({})
    m = llm()
    use = gr.State(model_default())
    box = gr.Textbox(placeholder="e.g. How did C do on the PHM test?", label="Question")
    box.submit(ask, [box, chat, state, use], [box, chat, state], api_name="ask")
    with gr.Row():
        for q in EXAMPLES:
            gr.Button(q, size="sm").click(_example(q), [chat, state, use], [box, chat, state],
                                          **quiet)
    if m is not None and m.available():
        toggle = gr.Checkbox(value=model_default(), label=f"Write answers with the local model "
                             f"({m.name}, CPU; opt-in, slower, checked against the facts)")
        toggle.change(lambda v: v, toggle, use, **quiet)
    gr.Markdown(footer())
    return chat
