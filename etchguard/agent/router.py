"""Deterministic router for the Ask-tab assistant (assistant work order, section 3.2).

route(question, last) -> Route. Keyword and alias tables pick one of the seven tools and its args.
Follow-ups ("what about E?", "and on synthetic?", "how did it do on LAM 9600") reuse the last
tool and args. Out-of-scope questions get a fixed refusal (no tool, no model). When nothing
matches confidently, Route.confident is False and the assistant may ask the local model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from etchguard.agent.assist_tools import glossary

DETECTOR_ALIASES = {"physics": "C", "pca": "E", "autoencoder": "AE", "auto-encoder": "AE",
                    "supervised": "I", "gradient boosting": "I", "random forest": "RF",
                    "transfer": "TL", "fine-tun": "TL", "pressure limit": "M0",
                    "limit alarm": "M0", "fixed limit": "M0", "robust z": "B", "fd-knn": "kNN",
                    "nearest neighbo": "kNN", "lstm": "LSTM-AE"}
DETECTORS = ["LSTM-AE", "B-nocontext", "C-hybrid", "C-ridge", "C-phys", "M0", "AE", "TL", "RF",
             "kNN", "B", "E", "C", "I"]
OFF_TOPIC = ("weather", "stock", "share price", "pasta", "recipe for", "cook", "world cup",
             "football", "soccer", "basketball", "movie", "song", "poem", "joke", "python",
             "javascript", "write me", "write a", "code ", "function to", "sort a list",
             "translate", "capital of", "president", "election", "bitcoin", "homework")
UNANSWERABLE = ("probability", "root cause", "will the pressure", "in two hours", "be in two",
                "tomorrow", "next week", "predict the", "will fail", "fails tomorrow", "caused",
                "who cause", "operator", "whose fault", "blame")
PROJECT_WORDS = ("etchguard", "detector", "alert", "alarm", "shutdown", "fault", "recall",
                 "sensor", "tool", "burden", "budget", "chance", "random", "bug", "etch",
                 "cool", "flowcool", "result", "cost", "pay", "window", "lead", "test",
                 "validation", "synthetic", "planted", "lam", "phm", "wafer", "model", "data",
                 "warning", "caught", "catch", "threshold", "score", "lock", "win", "won",
                 "compare", "bin", "precursor", "drift", "project", "glossary", "episode",
                 "recipe", "post-hoc")
TYPOS = {"teh": "the", "doesnt": "doesn't", "dont": "don't", "whats": "what's", "hows": "how's",
         "pls": "please", "plz": "please", "detecter": "detector", "detectors?": "detectors",
         "syntetic": "synthetic", "sythetic": "synthetic", "valdation": "validation"}
TOOL_RE = re.compile(r"\b([A-Z]?\d{2}_?M\d{2})\b", re.I)
WAFER_RE = re.compile(r"\b(l(?:29|31|33)\d{2})\b", re.I)
ALERT_RE = re.compile(r"\b([A-Z]?\d{2}_?M\d{2}@\d+)\b", re.I)
RESULT_WORDS = ("how did", "how'd", "how does", "do on", "did on", "recall", "caught", "catch",
                "result", "perform", "score on", "burden", "false alarm", "false alert",
                "lead", "better than", "random", "chance", "accuracy", "how good", "how well",
                "numbers")
FOLLOW_UP = re.compile(r"^(what about|how about|and( on| for| with)?|what of|same for|ok and|"
                       r"also)\b|^(and|on)\b")


@dataclass
class Route:
    kind: str                      # tool | refuse | sealed | switch | help
    tool: str | None = None
    args: dict = field(default_factory=dict)
    confident: bool = True
    why: str = ""


def normalize(q: str) -> str:
    words = [TYPOS.get(w, w) for w in (q or "").strip().split()]
    return " ".join(words)


def find_detectors(q: str) -> list[str]:
    ql = q.lower()
    found: list[str] = []
    for k, v in DETECTOR_ALIASES.items():
        if k in ql and v not in found:
            found.append(v)
    for m in re.finditer(r"\b(?:detector|model)s?\s+([A-Za-z0-9-]+)", q):
        cand = m.group(1).upper()
        if cand in DETECTORS and cand not in found:
            found.append(cand)
    for d in DETECTORS:
        if d in found:
            continue
        if d == "I":
            if re.search(r"\b(detector|model) I\b|\bI (detector|model|on)\b|\bof I\b|^I$|"
                         r"\band I\b|\bI and\b|, I\b", q):
                found.append(d)
        elif d in ("E", "C", "B"):
            if re.search(rf"(?<![\w-]){d}(?![\w-])", q) and not re.search(
                    rf"\b{d}\.(?=\s*[a-z])", q):
                found.append(d)
        elif re.search(rf"(?<![\w-]){re.escape(d)}(?![\w-])", q, re.I):
            found.append(d)
    order = {d: q.find(d) if q.find(d) >= 0 else 999 for d in found}
    return sorted(found, key=lambda d: order[d])


def find_dataset(ql: str) -> str | None:
    if re.search(r"synth|planted|simulat", ql):
        return "synthetic"
    if re.search(r"\blam\b|lam ?9600|lam9600|wafer|metal etch|real etch", ql):
        return "lam9600"
    if "validation" in ql:
        return "phm_validation"
    if re.search(r"\bphm\b|phm ?2018|\btest\b|real fab|real data|ion mill|fab data", ql):
        return "phm_test"
    return None


def find_term(ql: str) -> str | None:
    g = glossary()
    best = None
    for k, v in g.items():
        for a in [k.lower(), *v.get("aliases", [])]:
            if len(a) <= 2:
                if re.search(rf"(?<![\w-]){re.escape(a)}(?![\w-])", ql):
                    cand = k
                else:
                    continue
            elif a in ql:
                cand = k
            else:
                continue
            if best is None or len(a) > best[1]:
                best = (cand, len(a))
    return best[0] if best else None


def route(question: str, last: dict | None = None) -> Route:
    q = normalize(question)
    ql = q.lower()
    last = last or {}
    if not ql:
        return Route("help")
    if re.search(r"what (can|do) you (do|answer)|what can i ask|^help\b|^examples?\b", ql):
        return Route("help")
    if any(w in ql for w in OFF_TOPIC):
        return Route("refuse", why="off topic")
    if "sealed" in ql or "dashlink" in ql:
        return Route("sealed")
    if any(w in ql for w in UNANSWERABLE):
        return Route("refuse", why="not answerable from the results")
    dets = find_detectors(q)
    ds = find_dataset(ql)
    if re.search(r"\b(switch|use the|set the|change the|activate)\b", ql) and dets:
        return Route("switch", args={"detector": dets[0]})
    m = ALERT_RE.search(q)
    if m:
        aid = m.group(1)
        return Route("tool", "explain_alert", {"dataset": "synthetic" if aid[0] in "Ss" else
                                               (ds if ds and ds.startswith("phm") else "phm_test"),
                                               "alert_id": aid})
    m = WAFER_RE.search(q)
    if m:
        return Route("tool", "lam_wafer", {"wafer_id": m.group(1).lower()})
    m = TOOL_RE.search(q)
    if m:
        t = m.group(1)
        t = t.upper() if not t.lower().startswith("s") else t[0].upper() + t[1:].upper()
        dset = "synthetic" if t.startswith("S") else (ds if ds and ds.startswith("phm")
                                                      else "phm_test")
        return Route("tool", "tool_status", {"dataset": dset, "tool": t,
                                             "detector": dets[0] if dets else "C"})
    # follow-ups reuse the last tool
    fu = bool(FOLLOW_UP.search(ql)) or (last and len(ql.split()) <= 4 and (dets or ds)
                                        and not find_term_question(ql))
    pron = re.search(r"\b(it|that|this|they|them)\b", ql)
    if last.get("tool") and (fu or (pron and (ds or dets) and not find_term_question(ql))):
        args = dict(last.get("args", {}))
        tool = last["tool"]
        if tool == "explain_term" and (ds or pron):
            tool = "detector_results"
            args = {"dataset": ds or "phm_test", "detector": last["args"].get("term")}
        if "detector" in args and dets:
            args["detector"] = dets[0]
        if "detectors" in args and dets:
            args["detectors"] = dets if len(dets) > 1 else None
        if "dataset" in args and ds:
            args["dataset"] = ds
        if tool == "tool_status" and TOOL_RE.search(q):
            args["tool"] = TOOL_RE.search(q).group(1).upper()
        if tool == "detector_results" and args.get("detector") and args.get("dataset"):
            return Route("tool", tool, args)
        if tool != "detector_results":
            return Route("tool", tool, args)
    # cost / false alarms per catch / winner -> the locked detector on PHM test
    if re.search(r"\bpay\b|pays|paid off|cost|worth|break.?even|money|per catch|per caught|"
                 r"false (alarms|alerts) .*per", ql):
        return Route("tool", "detector_results", {"dataset": "phm_test", "detector": "C"})
    if re.search(r"\b(won|win|winner|winning|selected|chosen|locked in|pick(ed)?)\b|"
                 r"\blocked (detector|model|winner|result)|\bheadline\b", ql) \
            and not re.search(r"compare|rank", ql):
        return Route("tool", "detector_results", {"dataset": "phm_test", "detector": "C"})
    if re.search(r"\bwhy\b", ql) and re.search(r"fail|not work|n't work|doesn't|low|poor|hard|"
                                               r"bad|chance", ql) and ds != "synthetic":
        return Route("tool", "why_phm_fails", {})
    # what is / define <term>
    term = find_term(ql)
    metric = re.search(r"recall|lead|burden|false|caught|catch|precision|how (did|does|good|well)",
                       ql)
    if dets and metric:
        return Route("tool", "detector_results", {"dataset": ds or "phm_test",
                                                  "detector": dets[0]})
    if find_term_question(ql) and term and not any(w in ql for w in RESULT_WORDS[:11]):
        return Route("tool", "explain_term", {"term": term})
    if re.search(r"\bbug\b|the fix\b|you found", ql):
        return Route("tool", "explain_term", {"term": "alert bug"})
    # overview and dataset counts
    if re.search(r"etchguard|this project|overview|summar|in a nutshell|big picture|tl;?dr", ql) \
            or re.search(r"how many\b.*\b(tools|recipes|episodes|shutdowns|events|leaks?|faults|"
                         r"pressure)", ql):
        return Route("tool", "project_overview", {})
    by = ("lead" if "lead" in ql else "burden" if re.search(r"burden|false|lowest", ql)
          else "recall")
    if re.search(r"compar|\bbest\b|\brank|which detector|which model|\bvs\.?\b|versus|lowest|"
                 r"highest|side by side|all detectors|the detectors|detectors do", ql) \
            or len(dets) >= 2:
        return Route("tool", "compare_detectors",
                     {"dataset": ds or "phm_test", "detectors": dets if len(dets) >= 2 else None,
                      "by": by})
    if dets and (any(w in ql for w in RESULT_WORDS) or ds):
        return Route("tool", "detector_results", {"dataset": ds or "phm_test",
                                                  "detector": dets[0]})
    if dets and term:
        return Route("tool", "explain_term", {"term": term})
    if ds in ("synthetic", "lam9600"):
        return Route("tool", "compare_detectors", {"dataset": ds, "detectors": None,
                                                   "by": "recall"})
    if re.search(r"chance|random", ql):
        d = (last.get("args") or {}).get("detector") or "C"
        return Route("tool", "detector_results", {"dataset": "phm_test", "detector": d})
    if term:
        return Route("tool", "explain_term", {"term": term}, confident=False)
    if any(w in ql for w in PROJECT_WORDS):
        return Route("tool", "project_overview", {}, confident=False, why="vague")
    return Route("refuse", why="no project words")


def find_term_question(ql: str) -> bool:
    return bool(re.search(r"^(what|whats|what's|define|explain|meaning|describe|tell me about|"
                          r"who is)\b|what (is|are|does|do)\b|\bmean(s|ing)?\b|\bdefin", ql))
