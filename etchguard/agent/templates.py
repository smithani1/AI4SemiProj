"""Deterministic template answers, one per tool (the no-model assistant and the final fallback).
Every number comes from the tool facts, so a template answer always passes the check."""

from __future__ import annotations

import re

REFUSAL = ("That is outside what EtchGuard covers: I answer questions about this project's "
           "detectors, datasets and results.")
SEALED = ("The sealed DASHlink test was not run: its ground truth is not on the cluster, so there "
          "is no sealed-test recall to report.")
EXAMPLES = [
    "What is EtchGuard?",
    "Which detector won and why?",
    "How did the detectors do on LAM?",
    "Why does early warning fail on PHM?",
    "How did the detectors do on synthetic data?",
    "What was the bug you found?",
]


def _err(f: dict) -> str | None:
    if "not_available" in f:
        tools = ", ".join(f.get("synthetic_tools") or [])
        return f["not_available"] + (f" ({tools})." if tools else ".")
    if "error" in f:
        extra = ""
        if f.get("available_tools"):
            extra = " Tools in the demo data: " + ", ".join(f["available_tools"]) + "."
        elif f.get("available"):
            extra = " Available: " + ", ".join(f["available"]) + "."
        elif f.get("known_terms"):
            extra = " I can explain: " + ", ".join(f["known_terms"]) + "."
        return f"I could not find that: {f['error']}.{extra}"
    return None


def render(out: dict, question: str | None = None) -> str:
    f, tool = out["facts"], out["tool"]
    e = _err(f)
    if e:
        return e
    if tool == "project_overview" and question:
        c = _count(f, question.lower())
        if c:
            return c
    return {"project_overview": _overview, "explain_term": _term,
            "detector_results": _detector, "compare_detectors": _compare,
            "why_phm_fails": _why, "tool_status": _status,
            "explain_alert": _alert, "lam_results": _detector,
            "lam_wafer": _wafer}[tool](f)


def _overview(f):
    s = (f"EtchGuard asks two questions. Main: {f['main_question']}? Extension: can the same "
         f"approach {f['goal']}? A warning counts only if it starts "
         f"{f['warning_window_time_units']} time units before a shutdown. Synthetic planted "
         "faults check the pipeline.")
    s += (f" On PHM 2018 the {f['phm_headline']}; random alarm timing reaches "
          f"{f['phm_random_timing_recall']} on average (post-hoc).")
    if f.get("takeaway"):
        s += f" In short: {f['takeaway']}"
    if f.get("phm_episodes_total") is not None:
        bt = f.get("phm_episodes_by_fault_type") or {}
        s += (f" The PHM data has {f['phm_tools']} tools, {f['phm_recipes']} recipes and "
              f"{f['phm_episodes_total']} shutdown episodes ("
              + ", ".join(f"{k} {v}" for k, v in bt.items()) + ").")
    return s


def _count(f, ql: str) -> str | None:
    """A 'how many ...' question about the PHM data gets just that count."""
    if not re.search(r"how many|number of|count", ql) or f.get("phm_episodes_total") is None:
        return None
    bt = f.get("phm_episodes_by_fault_type") or {}
    for key, pat in (("Flowcool leak", r"leak"), ("FlowCool Pressure Dropped Below Limit",
                                                  r"drop|below"),
                     ("Flowcool Pressure Too High Check Flowcool Pump", r"too high|high")):
        if re.search(pat, ql) and key in bt:
            return f"The PHM 2018 data has {bt[key]} {key} shutdown episodes."
    if "recipe" in ql:
        return (f"The PHM 2018 data has {f['phm_recipes']} recipes "
                f"({f['phm_recipe_x_step']} recipe and step combinations).")
    if "tool" in ql:
        return f"The PHM 2018 data covers {f['phm_tools']} tools."
    if re.search(r"episode|shutdown|event|fault", ql):
        return (f"The PHM 2018 data has {f['phm_episodes_total']} shutdown episodes: "
                + ", ".join(f"{v} {k}" for k, v in bt.items()) + ".")
    return None


def _term(f):
    return f["meaning"]


def _detector(f):
    d = f["detector"]
    if "warning_sign_faults_caught" in f:
        s = (f"On {f['dataset']}, {d} caught {f['warning_sign_faults_caught']} faults with a "
             f"warning sign ({f['warning_sign_recall']}) and {f['sudden_faults_caught']} sudden "
             f"ones, with {f['background_false_alarms_per_1000_bins']} false alarms per 1,000 "
             "bins in quiet periods.")
        if f.get("selected_on_synthetic_validation"):
            s += " It is the detector the protocol selected on synthetic validation."
        if f.get("event_aware_warning_sign_caught"):
            s += (f" Under event-aware accounting (post-hoc) it catches "
                  f"{f['event_aware_warning_sign_caught']}.")
        return s
    if "faulty_wafers_flagged" in f:
        return (f"On LAM 9600, {d} flagged {f['faulty_wafers_flagged']} faulty wafers "
                f"({f['detection_rate']}) and falsely flagged "
                f"{f['normal_test_wafers_falsely_flagged']} normal test wafers. This is "
                "wafer-level fault detection, not early warning."
                + (f" {d} was {f['label']}." if f.get("label") else "")
                + (f" A post-hoc second pass with changed scaling, run after the first result "
                   f"was seen, flagged {f['posthoc_second_pass']} wafers; the first pass stays the "
                   "declared result." if f.get("posthoc_second_pass") else "")
                + (f" On a held-out experiment ({f['held_out_experiment']['label']}) it flags "
                   f"{f['held_out_experiment']['no_recentering']} wafers without re-centering and "
                   f"{f['held_out_experiment']['recentered']} wafers re-centered."
                   if f.get("held_out_experiment") else ""))
    s = (f"On {f['dataset']}, {d} warned of {f['caught']} shutdowns in time ({f['recall']}, 95% "
         f"CI {f['ci95']}) with {f['false_alarms_per_1000_bins']} false alarms per 1,000 bins")
    s += (f" and a median lead of {f['median_lead_time_units']:,} time units."
          if f.get("median_lead_time_units") is not None else ".")
    if f.get("random_timing_recall"):
        s += (f" Random alarm timing reaches {f['random_timing_recall']} on average, so it is "
              f"{'above' if f.get('above_chance') else 'not above'} chance (post-hoc).")
    if f.get("locked_winner"):
        tied = ", ".join(f.get("tied_on_validation_with") or [])
        leads = f.get("median_lead_on_validation") or {}
        s += (f" {d} was locked before the test: it tied {tied} on validation recall and won on "
              "the longer median lead ("
              + ", ".join(f"{k} {v:,.0f}" for k, v in leads.items()) + " time units).")
        s += (f" It raised {f['false_alerts_total']:,} false alerts, about "
              f"{f['false_alerts_per_catch']:,} per catch, so alerting pays only if a catch is "
              f"worth more than {f['break_even_ratio']:,} false-alarm checks (range "
              f"{f['break_even_range'][0]:,} to {f['break_even_range'][1]:,}; post-hoc).")
    if f.get("note"):
        s += f" Note: {f['note']}."
    return s


def _compare(f):
    rows = f["rows"]
    if "summary_in_order" in f:
        return " ".join(f["summary_in_order"])
    if rows and "faulty_wafers_flagged" in rows[0]:
        s = ("On LAM 9600: " + "; ".join(f"{r['detector']} flagged {r['faulty_wafers_flagged']} "
                                        f"faulty wafers, {r['normal_test_wafers_falsely_flagged']}"
                                        " normal wafers falsely" for r in rows) + ".")
        if f.get("added_later"):
            s += f" {' and '.join(f['added_later'])}: {next(iter(f['added_later'].values()))}."
        if f.get("posthoc_second_pass"):
            s += (" In a post-hoc second pass with changed scaling, run after the first result "
                  "was seen: " + "; ".join(f"{d} {v}" for d, v in
                                          f["posthoc_second_pass"].items()) + ".")
        if f.get("not_run_on_lam9600"):
            s += " Not run there: " + ", ".join(f["not_run_on_lam9600"]) + "."
        return s
    by = {"recall": "recall", "lead": "median lead", "burden": "lowest false-alarm rate"}[
        f.get("ranked_by", "recall")]
    s = (f"On {f['dataset']}: " + "; ".join(
        f"{r['detector']} {r['caught']} ({r['recall']}, {r['false_alarms_per_1000_bins']} false "
        "alarms per 1,000 bins" + (f", median lead {r['median_lead_time_units']:,}"
                                   if r.get("median_lead_time_units") is not None else "") + ")"
        for r in rows) + ".")
    s += f" Ranked by {by}: " + ", ".join(f["ranking"]) + f"; best is {f['best']}."
    if "above_chance" in f:
        ac = f["above_chance"]
        s += (f" Above random alarm timing (post-hoc): {', '.join(ac)}." if isinstance(ac, list)
              else " No detector is above random alarm timing (post-hoc).")
    if f.get("locked_winner"):
        s += f" The locked winner is {f['locked_winner']}."
    if f.get("note"):
        s += f" Note: {f['note']}."
    return s


def _why(f):
    r1, r2_, r3 = (f["reason_1_weak_precursors"], f["reason_2_background_alarms"],
                   f["reason_3_budget_did_not_transfer"])
    return (f"On PHM 2018 the {f['headline']}. Four reasons (background alarms and drift are "
            "post-hoc analyses): weak precursors "
            f"({r1['shutdowns_with_no_sensor_crossing']} of {r1['train_shutdowns']} train "
            f"shutdowns had no sensor cross its limit, and the most common fault, "
            f"{r1['most_common_fault']}, gains only {r1['its_best_sensor_lift_points']} points on "
            f"its best sensor); background alarms "
            f"({r2_['share_of_C_test_alerts_in_normal_operation']} "
            f"of C's test alerts fired in normal operation); the budget did not transfer (false "
            f"alarms went from {r3['validation_false_alarms_per_1000_bins']} on validation to "
            f"{r3['test_false_alarms_per_1000_bins']} per 1,000 bins on test); and gaps before "
            "many shutdowns.")


def _status(f):
    if "status" in f:
        return (f"{f['tool']} ({f['detector']}, {f['period']} period): status {f['status']}, "
                f"latest score {f['latest_score']} against a threshold of {f['threshold']}, "
                f"{'above' if f['above_threshold'] else 'not above'} it; open alert: "
                f"{f['open_alert']}. Largest deviations: "
                + ", ".join(f["largest_deviations"]) + f". {f['note'].capitalize()}.")
    return (f"In the {f['dataset']} demo data, {f['tool']} had {f['shutdowns']} shutdowns "
            f"({f['scored_shutdowns']} scored); {f['detector']} warned of {f['warned_in_time']} in "
            f"time and raised {f['false_alerts']} false alerts.")


def _wafer(f):
    return (f"LAM 9600 wafer {f['wafer']} (experiment {f['experiment']}, {f['split']} split) is "
            f"{f['truth']}; flagged by: {', '.join(f['flagged_by'])}. E's largest contributions: "
            + ", ".join(f["top_sensors_E"]) + "; these are associated with the score, not shown "
            "to cause it.")


def _alert(f):
    s = f"Alert {f['alert_id']} ({f['detector']} on {f['tool']}) "
    if f.get("lead_time_units") is not None:
        s += (f"warned {f['lead_time_units']:,} time units before a {f['fault']} shutdown, so it "
              "counts as a catch")
    else:
        s += f"was a {f['outcome']}"
    return s + (". Largest deviations: " + ", ".join(f["top_channels"])
                + "; these are associated with the alert, not shown to cause it.")
