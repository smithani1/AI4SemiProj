"""Ask-tab assistant: ROUTE -> TOOL -> ANSWER -> CHECK (assistant work order, section 3).

One router step (deterministic first, the local model only when unsure), one read-only tool call,
one answer step (local model, or a template when no model is available), one check. A failed
check gets one retry with a stricter prompt, then the template answer for that tool. Check
failures are logged to outputs/agent_logs/. No agent framework, no network.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

from etchguard.agent import prompts, router, templates
from etchguard.agent.assist_tools import DATASETS, DESCRIPTIONS, TOOL_NAMES, AssistTools, glossary
from etchguard.agent.check import check

ROOT = Path(__file__).resolve().parents[3]
LOGS = ROOT / "outputs/agent_logs"
DETS = ["M0", "B", "E", "C", "AE", "TL", "I", "RF", "LSTM-AE"]


def _fixed(kind: str, args: dict) -> str:
    if kind == "refuse":
        return templates.REFUSAL + " Try: " + "; ".join(templates.EXAMPLES[:3]) + "."
    if kind == "sealed":
        return templates.SEALED
    if kind == "switch":
        return (f"Switched: pick {args['detector']} in the PHM replay tab's detector menu to see "
                "its alerts.")
    return ("I answer questions about EtchGuard's detectors, datasets and results. For example: "
            + "; ".join(templates.EXAMPLES) + ".")


class Assistant:
    def __init__(self, res: dict, assets=None, legacy=None, public: bool = False, llm=None,
                 log_dir: Path | None = LOGS):
        self.tools = AssistTools(res, assets=assets, legacy=legacy, public=public)
        self.llm = llm            # LocalLLM-like (available(), chat(), name) or None
        self.last: dict = {}
        self.log_dir = log_dir

    def reset(self):
        self.last = {}

    @property
    def model_ready(self) -> bool:
        return self.llm is not None and self.llm.available()

    # ------------------------------------------------------------------ routing
    def _route(self, question: str) -> router.Route:
        r = router.route(question, self.last)
        if r.confident or not self.model_ready:
            return r
        try:
            msgs = prompts.route_messages(question, DESCRIPTIONS, DATASETS, DETS,
                                          list(glossary()), self.last)
            raw = self.llm.chat(msgs, self.llm.cfg["max_tokens_route"],
                                schema=prompts.route_schema(TOOL_NAMES, DATASETS, DETS,
                                                            list(glossary())))
            j = json.loads(raw)
            tool, args = j["tool"], j.get("args") or {}
            need = {"explain_term": ["term"], "detector_results": ["dataset", "detector"],
                    "compare_detectors": ["dataset"], "tool_status": ["dataset", "tool"],
                    "explain_alert": ["dataset", "alert_id"]}.get(tool, [])
            keep = {"project_overview": [], "why_phm_fails": [], "explain_term": ["term"],
                    "detector_results": ["dataset", "detector"],
                    "compare_detectors": ["dataset", "detector"]}.get(tool, need)
            args = {k: v for k, v in args.items() if k in keep}
            if tool == "compare_detectors":
                args.pop("detector", None)
            if all(k in args for k in need):
                return router.Route("tool", tool, args, confident=True, why="model")
        except Exception:  # noqa: BLE001 (bad JSON or model error: keep the keyword route)
            pass
        return r

    # ------------------------------------------------------------------ main entry
    def ask(self, question: str) -> dict:
        out = None
        for part in self.ask_stream(question):
            out = part
        return out

    def ask_stream(self, question: str) -> Iterator[dict]:
        """Yields dicts with the growing 'text'; the last one has 'final': True and the
        sources (tool, args, facts), mode (model|template|fixed) and check result."""
        t0 = time.perf_counter()
        r = self._route(question)
        if r.kind != "tool":
            yield {"final": True, "text": _fixed(r.kind, r.args), "mode": "fixed",
                   "kind": r.kind, "tool": None, "args": r.args, "facts": None,
                   "fallback": False, "latency_s": time.perf_counter() - t0, "route_by": r.why}
            return
        res = self.tools.call(r.tool, **r.args)
        self.last = {"tool": r.tool, "args": res["args"]}
        facts = res["facts"]
        base = {"kind": "tool", "tool": r.tool, "args": res["args"], "facts": facts,
                "source": res["source"], "route_by": r.why or "keywords"}
        template = templates.render(res, question)
        if not self.model_ready or "error" in facts or "not_available" in facts:
            yield {**base, "final": True, "text": template, "mode": "template",
                   "fallback": self.llm is not None and not self.model_ready,
                   "check": check(template, facts), "latency_s": time.perf_counter() - t0}
            return
        text, attempts = "", []
        try:
            buf = ""
            for piece in self.llm.chat(prompts.answer_messages(question, facts, draft=template),
                                       self.llm.cfg["max_tokens_answer"], stream=True):
                buf += piece
                yield {**base, "final": False, "text": buf}
            text = buf.strip()
            c = check(text, facts, template)
            attempts.append({"text": text, "check": c})
            if not c["ok"]:
                bad = ", ".join(c["bad_numbers"] + c["bad_names"] + c["banned"])
                text = self.llm.chat(prompts.answer_messages(question, facts, bad, text,
                                                             draft=template),
                                     self.llm.cfg["max_tokens_answer"]).strip()
                c = check(text, facts, template)
                attempts.append({"text": text, "check": c})
        except Exception as e:  # noqa: BLE001 (model error mid-answer: template)
            attempts.append({"text": "", "check": {"ok": False, "error": str(e)}})
            c = {"ok": False}
        if text and c.get("ok"):
            yield {**base, "final": True, "text": text, "mode": "model", "fallback": False,
                   "retried": len(attempts) > 1, "check": c, "attempts": attempts,
                   "latency_s": time.perf_counter() - t0}
            return
        self._log(question, facts, attempts)
        yield {**base, "final": True, "text": template, "mode": "template", "fallback": True,
               "retried": True, "check": check(template, facts), "attempts": attempts,
               "latency_s": time.perf_counter() - t0}

    def _log(self, question, facts, attempts):
        if self.log_dir is None:
            return
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / "check_failures.jsonl", "a") as fh:
                fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "question": question, "facts": facts,
                                     "attempts": attempts}, default=str) + "\n")
        except OSError:
            pass
