"""Answer check for the Ask-tab assistant: every number in an answer must come from the tool facts.

Numbers are extracted as fractions (2/43), percentages (4.7%), decimals and integers (1,597).
A number matches a fact value when it equals it at the precision shown, also as a percentage
(0.047 <-> 4.7%) or a fraction part. Tool ids (06M02, S11_M01), alert ids (06M02@14590030),
detector names (M0) and dataset names (LAM 9600, PHM 2018) are not numbers.
"""

from __future__ import annotations

import json
import math
import re

BANNED = ["statistically better", "impossible", "state of the art", "state-of-the-art",
          "outperforms", "root cause", "proves"]
DETECTORS = {"M0", "B", "B-nocontext", "E", "C", "C-ridge", "C-phys", "C-hybrid", "AE", "TL",
             "I", "RF", "LSTM-AE"}
_STRIP = [re.compile(p) for p in (
    r"\S+@\d+",                       # alert ids
    r"\b[A-Z]?\d{2}_?M\d{2}\b",       # tool ids
    r"\bLAM ?9600\b", r"\bPHM ?2018\b", r"\bM0\b", r"\bT²|\bT2\b", r"\bQwen[\w.-]*",
    r"per 1,?000 bins", r"\bModules? \d+(?:, \d+)*", r"\b95% (?:CI|confidence)")]
_NUM = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*/\s*(\d[\d,]*)(?![\w.])"
                  r"|(?<![\w.])(-?\d[\d,]*(?:\.\d+)?)(\s*%)?")


def numbers_in(text: str) -> list[dict]:
    """[{'value': float, 'decimals': int, 'pct': bool, 'frac': (a, b) | None, 'token': str}]"""
    t = text or ""
    for p in _STRIP:
        t = p.sub(" ", t)
    out = []
    for m in _NUM.finditer(t):
        if m.group(1):
            a, b = (float(x.replace(",", "")) for x in (m.group(1), m.group(2)))
            out.append({"value": a, "decimals": 0, "pct": False, "frac": (a, b),
                        "token": m.group(0)})
            continue
        tok = m.group(3)
        if tok in ("-",) or tok.endswith(","):
            tok = tok.rstrip(",")
        try:
            v = float(tok.replace(",", ""))
        except ValueError:
            continue
        dec = len(tok.split(".")[1]) if "." in tok else 0
        out.append({"value": v, "decimals": dec, "pct": bool(m.group(4)), "frac": None,
                    "token": m.group(0).strip()})
    return out


def fact_values(facts) -> list[float]:
    """Every number inside the facts (numbers, numeric strings, fractions inside strings)."""
    vals: list[float] = []

    def walk(x):
        if isinstance(x, bool) or x is None:
            return
        if isinstance(x, int | float):
            if math.isfinite(x):
                vals.append(float(x))
        elif isinstance(x, str):
            for n in numbers_in(x):
                vals.append(n["value"])
                if n["frac"]:
                    vals.append(n["frac"][1])
                if n["pct"]:
                    vals.append(n["value"] / 100)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list | tuple):
            for v in x:
                walk(v)
    walk(facts)
    return vals


def _close(shown: float, decimals: int, fact: float) -> bool:
    tol = 0.5 * 10 ** (-decimals) + 1e-9
    return abs(shown - fact) <= tol or abs(shown - round(fact, decimals)) <= 1e-9


def number_ok(n: dict, vals: list[float]) -> bool:
    if n["frac"]:
        a, b = n["frac"]
        return any(abs(a - v) < 1e-9 for v in vals) and any(abs(b - v) < 1e-9 for v in vals)
    v, d = n["value"], n["decimals"]
    for f in vals:
        if _close(v, d, f):
            return True
        if n["pct"] and _close(v, d, 100 * f):
            return True
    return False  # a bare 4.7 for a fact 0.047 does not match: percentages need the % sign


CLAIM_CHANCE = re.compile(r"(better|more) than (just )?(random|chance)|above (random|chance)|"
                          r"beats? (random|chance)|significant(ly)?(?! *\(post)", re.I)
NEGATED = re.compile(r"\b(not|no|isn't|is not|n't|never|neither|nor)\b[^.]{0,40}$", re.I)


def _claims_ok(answer: str, facts) -> list[str]:
    """Claims the facts contradict: 'better than chance' or 'significant' when the facts say
    otherwise (a misattribution the number check cannot see)."""
    blob = json.dumps(facts).lower()
    allow = '"above_chance": true' in blob or ("significant" in blob and "not significant"
                                                not in blob)
    bad = []
    for m in CLAIM_CHANCE.finditer(answer or ""):
        if allow or NEGATED.search(answer[:m.start()]):
            continue
        bad.append(m.group(0))
    return bad


def check(answer: str, facts, draft: str | None = None) -> dict:
    """{'ok': bool, 'bad_numbers': [...], 'bad_names': [...], 'banned': [...]}. With a draft,
    numbers must also appear in the draft (the model rewrites the draft, it adds no numbers)."""
    vals = fact_values(facts)
    bad = [n["token"] for n in numbers_in(answer) if not number_ok(n, vals)]
    if draft is not None:
        dvals = fact_values(draft)
        bad += [n["token"] for n in numbers_in(answer)
                if n["token"] not in bad and not number_ok(n, dvals)]
    names = re.findall(r"\b(?:detector|model)\s+([A-Z][A-Za-z0-9-]*)\b", answer or "")
    bad_names = [x for x in names if x not in DETECTORS]
    low = (answer or "").lower()
    banned = [w for w in BANNED if re.search(rf"\b{re.escape(w)}\b", low)]
    if "—" in (answer or ""):
        banned.append("em dash")
    banned += [f"unsupported claim: {x}" for x in _claims_ok(answer, facts)]
    return {"ok": not (bad or bad_names or banned), "bad_numbers": bad, "bad_names": bad_names,
            "banned": banned}
