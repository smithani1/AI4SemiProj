"""Prompts for the local model (assistant work order, sections 3.2 and 3.3). Kept short: small
models follow short instructions better."""

from __future__ import annotations

import json

ANSWER_SYSTEM = """You explain results of the EtchGuard project to an engineer.
Use ONLY the FACTS below. Every number you write must appear in FACTS exactly.
If FACTS mark something post-hoc, say "post-hoc".
Write 1 to 4 short plain sentences. No lists, no headings, no em dashes.
Do not speculate beyond FACTS. If FACTS do not answer the question, say so in one sentence.
DRAFT is a correct answer built from FACTS. Rewrite DRAFT as a short, friendly answer to the
question. Keep every number that answers the question and what it refers to. Add no numbers."""

RETRY = ("Your last answer used a number or name not in FACTS ({bad}). Use only FACTS. "
         "Copy numbers exactly as they appear in FACTS.")

ROUTE_SYSTEM = """You route a question about the EtchGuard project to exactly one tool.
Reply with JSON only: {{"tool": <name>, "args": {{...}}}}.
Tools:
{tools}
Allowed values: dataset in {datasets}; detector in {detectors}; term in {terms}.
Previous turn: {last}"""


def answer_messages(question: str, facts: dict, retry_bad: str | None = None,
                    previous: str | None = None, draft: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"Question: {question}\nFACTS: "
                                        + json.dumps(facts, separators=(",", ":"))
                                        + (f"\nDRAFT: {draft}" if draft else "")}]
    if retry_bad:
        msgs += [{"role": "assistant", "content": previous or ""},
                 {"role": "user", "content": RETRY.format(bad=retry_bad)}]
    return msgs


def route_messages(question: str, descriptions: dict, datasets, detectors, terms,
                   last: dict | None) -> list[dict]:
    tools = "\n".join(f"- {k}: {v}" for k, v in descriptions.items())
    sys = ROUTE_SYSTEM.format(tools=tools, datasets=list(datasets), detectors=list(detectors),
                              terms=list(terms), last=json.dumps(last or {}))
    return [{"role": "system", "content": sys}, {"role": "user", "content": question}]


def route_schema(tool_names, datasets, detectors, terms) -> dict:
    """JSON schema for the router reply; llama.cpp turns it into a grammar so the model can only
    emit a valid tool name and valid argument values."""
    return {"type": "object", "properties": {
        "tool": {"type": "string", "enum": list(tool_names)},
        "args": {"type": "object", "properties": {
            "dataset": {"type": "string", "enum": list(datasets)},
            "detector": {"type": "string", "enum": list(detectors)},
            "term": {"type": "string", "enum": list(terms)}}}},
        "required": ["tool", "args"]}
