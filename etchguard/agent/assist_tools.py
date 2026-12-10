"""The nine read-only tools of the Ask-tab assistant (assistant work order, section 3.1).

Each tool returns {"tool", "args", "facts", "source"}; facts are compact JSON with only the fields
an answer needs, already rounded the way an answer would show them. Every number an answer may
use is in the facts; the check (check.py) rejects any other number.

Data sources (read-only): results/final_results.json (always); the app demo assets through an
injected `assets` object (app/data.py: datasets(), tools(), load(), public()); and, in local mode
only, the legacy bundle tools (etchguard.agent.tools.Tools) for live tool status and dataset counts.
Public mode never touches PHM demo assets or bundles.

The legacy etchguard.agent.tools module (bundle tools, incl. sql_aggregate) stays for the MCP
server; the assistant does not expose sql_aggregate.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

GLOSSARY = Path(__file__).with_name("glossary.yaml")
DATASETS = ("phm_test", "phm_validation", "synthetic", "lam9600")
DATASET_NAMES = {"phm_test": "PHM 2018 test (locked, run once)",
                 "phm_validation": "PHM 2018 validation",
                 "synthetic": "synthetic planted faults (test split)",
                 "lam9600": "LAM 9600 metal etch (wafer-level detection)"}
MAIN = ["M0", "E", "C", "AE", "I"]
LAM_DETS = ["M0", "B", "E", "AE", "kNN"]
POSTHOC = "post-hoc, exploratory"
VAL_NOTE = ("validation was used to set thresholds and pick the winner, so validation numbers "
            "are optimistic")
TOOL_NAMES = ["project_overview", "explain_term", "detector_results", "compare_detectors",
              "why_phm_fails", "tool_status", "explain_alert", "lam_results", "lam_wafer"]
DESCRIPTIONS = {
    "lam_results": "one detector on LAM 9600 wafers: detection, false alarms, held-out experiment",
    "lam_wafer": "one LAM 9600 wafer: fault, flagged or not, top sensors (local mode only)",
    "project_overview": "what EtchGuard is, its goal, datasets and headline result per dataset",
    "explain_term": "plain-language meaning of a detector or term (burden, lead, window, bug...)",
    "detector_results": "how one detector did on one dataset (catches, recall, false alarms)",
    "compare_detectors": "several detectors side by side on one dataset",
    "why_phm_fails": "why early warning does not work on PHM 2018",
    "tool_status": "alerts, shutdowns and catches for one tool in the demo data",
    "explain_alert": "what one alert was: start, lead, matched fault or false alert, channels",
}


def pct(x, k=1):
    return None if x is None else f"{100 * float(x):.{k}f}%"


def r2(x, k=2):
    return None if x is None else round(float(x), k)


@lru_cache(maxsize=1)
def glossary() -> dict:
    return yaml.safe_load(GLOSSARY.read_text())


def term_key(text: str) -> str | None:
    """Glossary key for a term or alias (exact key match first, then aliases)."""
    t = (text or "").strip().lower()
    g = glossary()
    for k in g:
        if k.lower() == t:
            return k
    for k, v in g.items():
        if t in v.get("aliases", []):
            return k
    return None


class AssistTools:
    def __init__(self, res: dict, assets=None, legacy=None, public: bool = False):
        """res: final_results.json; assets: app.data-like object or None; legacy: callable
        returning an etchguard.agent.tools.Tools (local mode only) or None."""
        self.res, self.assets, self._legacy, self.public = res, assets, legacy, public

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, /, **args) -> dict:
        if name not in TOOL_NAMES:
            return self._out(name, args, {"error": f"unknown tool {name}"}, "")
        try:
            return getattr(self, name)(**args)
        except (KeyError, TypeError, ValueError) as e:
            return self._out(name, args, {"error": str(e)}, "")

    @staticmethod
    def _out(tool, args, facts, source):
        return {"tool": tool, "args": args, "facts": facts, "source": source}

    def legacy(self):
        if self.public or self._legacy is None:
            return None
        try:
            return self._legacy()
        except Exception:  # noqa: BLE001 (bundle missing: answer without it)
            return None

    # ------------------------------------------------------------------ 1 overview
    def project_overview(self) -> dict:
        R = self.res
        ph, pr = R["phm"]["locked"], R["phm"]["protocol"]
        syn = R.get("synthetic", {})
        lam = (R.get("lam9600") or {}).get("results") or {}
        ld = lam.get("detectors", {})
        best = max(ld, key=lambda d: (ld[d]["detected"], -ld[d]["false_alarms"])) if ld else None
        f = {"main_question": "can detectors trained only on normal wafers flag faulty wafers on a "
                              "real etch tool (LAM 9600)",
             "goal": "warn of FlowCool cooling-fault shutdowns on ion-mill etch tools before they "
                     "happen, without fault labels, under a fixed false-alarm budget (PHM 2018)",
             "warning_window_time_units": f"{pr['L']:,.0f} to {pr['H']:,.0f}",
             "alarm_budget": "1 false alert per 1,000 bins",
             "bin_width_time_units": pr["W"],
             "datasets": ["LAM 9600 metal etch", "PHM 2018 ion mill", "synthetic planted faults"],
             "synthetic_headline": (syn.get("framing") or {}).get("lines", [None])[0],
             "lam9600_headline": (f"{best} flagged {ld[best]['detected']}/{ld[best]['faulty']} "
                                  f"faulty wafers" if best else None),
             "phm_headline": (f"locked detector {ph['detector']} warned of {ph['test_caught']}/"
                              f"{ph['test_events']} test shutdowns"),
             "phm_random_timing_recall": pct((ph.get("chance") or {}).get("mean")),
             "phm_random_timing_label": POSTHOC,
             "takeaway": (R.get("takeaway") or {}).get("line")}
        lg = self.legacy()
        if lg is not None:
            try:
                ev = lg.dataset_stats("events_by_type")
                f["phm_episodes_total"] = ev["episodes_total"]
                f["phm_episodes_by_fault_type"] = ev["episodes_by_type"]
                f["phm_tools"] = len(lg.dataset_stats("tools")["tools"])
                rc = lg.dataset_stats("recipe_counts")
                f["phm_recipes"] = rc.get("recipes")
                f["phm_recipe_x_step"] = rc.get("recipe_x_step")
            except Exception:  # noqa: BLE001
                pass
        return self._out("project_overview", {}, f, "results/final_results.json"
                         + (", audit/audit.json, split_manifest.json" if lg else ""))

    # ------------------------------------------------------------------ 2 glossary
    def explain_term(self, term: str) -> dict:
        k = term_key(term)
        if k is None:
            return self._out("explain_term", {"term": term},
                             {"error": f"no glossary entry for {term!r}",
                              "known_terms": list(glossary())}, "glossary.yaml")
        e = glossary()[k]
        return self._out("explain_term", {"term": k}, {"term": k, "meaning": " ".join(e["text"]
                                                                                    .split())},
                         "src/etchguard/agent/glossary.yaml")

    # ------------------------------------------------------------------ 3 one detector
    def _phm_row(self, key: str, d: str) -> dict | None:
        r = self.res["phm"].get(key, {}).get(d)
        if not r and d == "kNN":
            r = (self.res["phm"].get("knn_exploratory") or {}).get(
                "test" if key == "test_all_detectors" else "validation", {})
            if "recall" in r:
                r = {**r, "label": "added after lock, exploratory; it cannot change the headline"}
            else:
                r = None
        if not r:
            return None
        ch = r.get("chance") or {}
        out = {"detector": d, "caught": f"{r['caught']}/{r['events']}",
               "recall": pct(r["recall"]), "ci95": f"{pct(r['ci95'][0])} to {pct(r['ci95'][1])}",
               "false_alarms_per_1000_bins": r2(r["burden_per_1000"]),
               "median_lead_time_units": (None if r.get("median_lead") is None
                                          else round(r["median_lead"]))}
        if r.get("label") and d == "kNN":
            out["note"] = r["label"]
        if ch.get("mean") is not None:
            out["random_timing_recall"] = pct(ch["mean"])
            out["above_chance"] = bool(r.get("above_chance"))
            out["chance_label"] = POSTHOC
        return out

    def detector_results(self, dataset: str, detector: str) -> dict:
        R, d = self.res, detector
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}")
        src = "results/final_results.json"
        if dataset.startswith("phm"):
            key = "test_all_detectors" if dataset == "phm_test" else "validation"
            f = self._phm_row(key, d)
            if f is None:
                return self._out("detector_results", {"dataset": dataset, "detector": d},
                                 {"error": f"no {d} result on {dataset}"}, src)
            f["dataset"] = DATASET_NAMES[dataset]
            if dataset == "phm_validation":
                f["note"] = "; ".join(x for x in (f.get("note"), VAL_NOTE) if x)
            L = R["phm"]["locked"]
            if dataset == "phm_test" and d == L["detector"] and all(
                    k in L for k in ("false_alerts", "fa_per_catch", "break_even", "vs_M0")):
                # (a results file without the post-hoc cost fields gets the plain row only)
                sel = R["phm"].get("selection") or {}
                f.update({
                    "locked_winner": True,
                    "why_it_won": sel.get("rule"),
                    "tied_on_validation_with": [x for x in sel.get("tied_with", []) if x != d],
                    "median_lead_on_validation": sel.get("median_lead_of_tied"),
                    "false_alerts_total": L["false_alerts"],
                    "false_alerts_per_catch": round(L["fa_per_catch"]),
                    "break_even_ratio": round(L["break_even"]["value"]),
                    "break_even_range": [round(x) for x in L["break_even"]["range"]],
                    "cost_label": POSTHOC + "; a catch must be worth more than this many "
                                  "false-alarm checks for alerting to pay",
                    "vs_M0": f"{L['vs_M0']['caught'][0]} vs {L['vs_M0']['caught'][1]} catches, "
                             f"p = {L['vs_M0']['p']:.2f}, not significant",
                    "budget_per_1000_bins": 1})
            return self._out("detector_results", {"dataset": dataset, "detector": d}, f, src)
        if dataset == "synthetic":
            bt = R["synthetic"]["by_event_type"]
            x = bt["detectors"].get(d)
            kn = ((R["synthetic"].get("event_aware_sensitivity") or {}).get("detectors", {})
                  .get("kNN") or {}).get("prereg") if d == "kNN" else None
            if x is None and kn:
                x = {"precursor": {"caught": kn["precursor_caught"],
                                   "events": kn["precursor_events"],
                                   "recall": kn["precursor_caught"] / kn["precursor_events"]},
                     "abrupt": {"caught": kn["abrupt_caught"], "events": kn["abrupt_events"]},
                     "background_false_alerts_per_1000_bins":
                         kn["background_false_alerts_per_1000_bins"]}
            if x is None:
                return self._out("detector_results", {"dataset": dataset, "detector": d},
                                 {"error": f"no {d} result on synthetic"}, src)
            f = {"detector": d, "dataset": DATASET_NAMES[dataset],
                 "warning_sign_faults_caught": f"{x['precursor']['caught']}/"
                                               f"{x['precursor']['events']}",
                 "warning_sign_recall": pct(x["precursor"]["recall"]),
                 "sudden_faults_caught": f"{x['abrupt']['caught']}/{x['abrupt']['events']}",
                 "background_false_alarms_per_1000_bins":
                     r2(x["background_false_alerts_per_1000_bins"]),
                 "selected_on_synthetic_validation": d == bt["locked"]}
            ea = (R["synthetic"].get("event_aware_sensitivity") or {}).get("detectors", {}).get(d)
            if ea:
                e = ea["event_aware"]
                f["event_aware_warning_sign_caught"] = (f"{e['precursor_caught']}/"
                                                        f"{e['precursor_events']}")
                f["event_aware_label"] = POSTHOC + " (re-alerts inside a fault's own warning "\
                                                   "window not charged)"
            return self._out("detector_results", {"dataset": dataset, "detector": d}, f, src)
        f = self.lam_results(d)["facts"]
        return self._out("detector_results", {"dataset": dataset, "detector": d}, f, src)

    # ------------------------------------------------------------------ 4 compare
    def compare_detectors(self, dataset: str, detectors: list[str] | None = None,
                          by: str = "recall") -> dict:
        R = self.res
        if dataset not in DATASETS:
            raise ValueError(f"dataset must be one of {DATASETS}")
        args = {"dataset": dataset, "detectors": detectors, "by": by}
        src = "results/final_results.json"
        if dataset.startswith("phm"):
            key = "test_all_detectors" if dataset == "phm_test" else "validation"
            pool = list(R["phm"][key])
            dets = [d for d in (detectors or MAIN) if d in pool]
            rows = [self._phm_row(key, d) for d in dets]
            raw = R["phm"][key]
            metric = {"recall": lambda d: raw[d]["recall"],
                      "lead": lambda d: raw[d]["median_lead"] or 0,
                      "burden": lambda d: -raw[d]["burden_per_1000"]}[by]
            best = max(dets, key=metric) if dets else None
            f = {"dataset": DATASET_NAMES[dataset], "rows": rows, "ranked_by": by,
                 "best": best, "ranking": sorted(dets, key=metric, reverse=True)}
            if dataset == "phm_validation":
                f["note"] = VAL_NOTE
                f["locked_winner"] = R["phm"]["locked"]["detector"]
            else:
                f["above_chance"] = [d for d in dets if raw[d].get("above_chance")] or "none"
                f["chance_label"] = POSTHOC
            return self._out("compare_detectors", args, f, src)
        if dataset == "synthetic":
            bt = R["synthetic"]["by_event_type"]["detectors"]
            dets = [d for d in (detectors or MAIN) if d in bt]
            rows = [{"detector": d,
                     "warning_sign_faults_caught": f"{bt[d]['precursor']['caught']}/"
                                                   f"{bt[d]['precursor']['events']}",
                     "sudden_faults_caught": f"{bt[d]['abrupt']['caught']}/"
                                             f"{bt[d]['abrupt']['events']}"} for d in dets]
            return self._out("compare_detectors", args, {
                "dataset": DATASET_NAMES[dataset], "rows": rows,
                "summary_in_order": R["synthetic"]["framing"]["lines"]}, src)
        ld = self._lam_det()
        dets = [d for d in (detectors or LAM_DETS) if d in ld]
        rows = [{"detector": d, "faulty_wafers_flagged": f"{ld[d]['detected']}/{ld[d]['faulty']}",
                 "normal_test_wafers_falsely_flagged":
                     f"{ld[d]['false_alarms']}/{ld[d]['test_normals']}"} for d in dets]
        return self._out("compare_detectors", args, {
            "dataset": DATASET_NAMES[dataset], "rows": rows,
            "not_run_on_lam9600": [d for d in MAIN if d not in ld],
            "added_later": {d: ld[d]["label"] for d in ("B", "kNN")
                            if d in dets and ld[d].get("label")},
            "posthoc_second_pass": {
                d: f"{r['detected']}/{r['faulty']} faulty, {r['false_alarms']}/"
                   f"{r['test_normals']} normal"
                for d, r in (((self.res.get("lam9600") or {}).get("rescore_posthoc") or {})
                             .get("detectors") or {}).items() if d in dets},
            "note": "wafer-level fault detection, not early warning"}, src)

    # ------------------------------------------------------------------ LAM 9600
    def _lam_det(self) -> dict:
        x = self.res.get("lam9600") or {}
        return x.get("detectors") or (x.get("results") or {}).get("detectors", {})

    def lam_results(self, detector: str) -> dict:
        x, d = self.res.get("lam9600") or {}, detector
        det, args = self._lam_det(), {"detector": d}
        src = "results/final_results.json"
        if d not in det:
            return self._out("lam_results", args, {"error": f"{d} was not run on LAM 9600",
                                                   "available": list(det)}, src)
        r = det[d]
        f = {"detector": d, "dataset": DATASET_NAMES["lam9600"],
             "faulty_wafers_flagged": f"{r['detected']}/{r['faulty']}",
             "detection_rate": pct(r["detection_rate"]),
             "normal_test_wafers_falsely_flagged": f"{r['false_alarms']}/{r['test_normals']}",
             "note": "wafer-level fault detection, not early warning"}
        if d in ("B", "kNN") and "label" in r:
            f["label"] = r["label"]
        r2 = ((x.get("rescore_posthoc") or {}).get("detectors") or {}).get(d)
        if r2:
            f["posthoc_second_pass"] = (
                f"{r2['detected']}/{r2['faulty']} faulty, {r2['false_alarms']}/"
                f"{r2['test_normals']} normal")
        if "loeo" in x:
            a, b = (x["loeo"][k]["pooled"][d] for k in ("primary_no_recentering",
                                                        "secondary_recentered"))
            f["held_out_experiment"] = {
                "label": x["additions"]["robustness_label"],
                "no_recentering": f"{a['detected']}/{a['faulty']} faulty, "
                                  f"{a['false_alarms']}/{a['test_normals']} normal",
                "recentered": f"{b['detected']}/{b['faulty']} faulty, "
                              f"{b['false_alarms']}/{b['test_normals']} normal"}
        return self._out("lam_results", args, f, src)

    def lam_wafer(self, wafer_id: str) -> dict:
        args, src = {"wafer_id": wafer_id}, "app/assets/local/lam9600/wafers.csv"
        if self.public:
            return self._out("lam_wafer", args, {"not_available": "Per-wafer LAM 9600 data is not "
                                                 "in the public version"}, src)
        path = getattr(self.assets, "ASSETS", None)
        p = None if path is None else path / "local" / "lam9600" / "wafers.csv"
        if p is None or not p.exists():
            return self._out("lam_wafer", args, {"error": "no per-wafer LAM data here"}, src)
        import json

        import pandas as pd

        t = pd.read_csv(p)
        t = t[t["wafer_id"].str.lower() == wafer_id.lower()]
        if not len(t):
            return self._out("lam_wafer", args, {"error": f"no wafer {wafer_id}"}, src)
        w = t.iloc[0]
        return self._out("lam_wafer", args, {
            "wafer": str(w["wafer_id"]), "experiment": int(w["experiment"]),
            "split": str(w["split"]),
            "truth": "normal" if w["label"] == "normal" else f"faulty ({w['fault_name']})",
            "flagged_by": [d for d in LAM_DETS if bool(w[f"alarm_{d}"])] or ["none"],
            "top_sensors_E": list(json.loads(w["top5_E"]))[:3]}, src)

    # ------------------------------------------------------------------ 5 why PHM fails
    def why_phm_fails(self) -> dict:
        P = self.res["phm"]
        L = P["locked"]
        bs = (P.get("background_share") or {}).get("test") or {}
        dr = P.get("drift") or {}
        si = ((P.get("sensor_importance") or {}).get("phm")) or {}
        drop = [r for r in si.get("table", []) if r["group"] == "FlowCool Pressure Dropped "
                                                                  "Below Limit"]
        best_drop = max(drop, key=lambda r: r["lift"]) if drop else None
        f = {"headline": f"locked {L['detector']} warned of {L['test_caught']}/{L['test_events']}"
                         f" test shutdowns",
             "reason_1_weak_precursors": {
                 "train_shutdowns": si.get("n_events"),
                 "shutdowns_with_no_sensor_crossing": (si.get("first_to_cross") or {}).get("none"),
                 "most_common_fault": "Dropped Below Limit",
                 "its_shutdowns": best_drop["n_events"] if best_drop else None,
                 "its_best_sensor_lift_points": (round(100 * best_drop["lift"])
                                                 if best_drop else None)},
             "reason_2_background_alarms": {
                 "share_of_C_test_alerts_in_normal_operation": pct(bs.get("share"), 0),
                 "background_alerts": bs.get("background"), "all_alerts": bs.get("alerts")},
             "reason_3_budget_did_not_transfer": {
                 "validation_false_alarms_per_1000_bins": r2(L["validation_burden_per_1000"]),
                 "test_false_alarms_per_1000_bins": r2(L["burden_per_1000"]),
                 "tools_more_than_doubled": dr.get("tools_over_2x"),
                 "tools_compared": dr.get("tools_with_ratio")},
             "reason_4_gaps": "many shutdowns follow a silent stretch with no sensor rows, so "
                              "the warning window often covers the time before the silence",
             "label": POSTHOC + " (all reasons; the headline is the locked result)"}
        return self._out("why_phm_fails", {}, f, "results/final_results.json")

    # ------------------------------------------------------------------ 6 tool status
    def _phm_blocked(self, tool, args):
        return self._out(tool, args, {
            "not_available": "PHM traces aren't in the public version; ask about a synthetic "
                             "tool instead",
            "synthetic_tools": self.assets.tools("synthetic") if self.assets else []}, "")

    def tool_status(self, dataset: str, tool: str, detector: str = "C") -> dict:
        args = {"dataset": dataset, "tool": tool, "detector": detector}
        if dataset.startswith("phm") and self.public:
            return self._phm_blocked("tool_status", args)
        a = self.assets
        avail = a.tools(dataset) if (a is not None and dataset in a.datasets()) else []
        if tool in avail:
            d = a.load(dataset)
            ev = d["events"][d["events"]["tool"] == tool]
            el = ev[ev["eligible"].astype(bool)]
            col = f"caught__{detector}"
            warned = int(sum(bool(v) for v in el[col] if v == v and v is not None)) \
                if col in el else 0
            al = d["alerts"][(d["alerts"]["tool"] == tool) & (d["alerts"]["detector"] == detector)]
            return self._out("tool_status", args, {
                "tool": tool, "dataset": DATASET_NAMES.get(dataset, dataset),
                "detector": detector, "shutdowns": len(ev), "scored_shutdowns": len(el),
                "warned_in_time": warned,
                "false_alerts": int(al["outcome"].isin(["background", "in_event_window"]).sum()),
                "alerts_total": len(al)}, f"demo assets ({dataset})")
        lg = self.legacy() if dataset.startswith("phm") else None
        if lg is not None:
            r = lg.call("get_status", tool=tool, detector=detector)
            if "error" not in r:
                return self._out("tool_status", args, {
                    "tool": tool, "detector": r["detector"], "period": r["split"],
                    "status": r["status"], "latest_score": r2(r["latest_score"], 3),
                    "threshold": r2(r["threshold"], 3),
                    "above_threshold": r["above_threshold"],
                    "open_alert": r["open_alert"] or "none",
                    "largest_deviations": [x["channel"] for x in r["top_deviations"]],
                    "note": "the score is a relative abnormality, not a probability"},
                    "locked bundle scores (local mode)")
        return self._out("tool_status", args, {
            "error": f"no tool {tool} in the {dataset} demo data", "available_tools": avail}, "")

    # ------------------------------------------------------------------ 7 explain alert
    def explain_alert(self, dataset: str, alert_id: str) -> dict:
        args = {"dataset": dataset, "alert_id": alert_id}
        if dataset.startswith("phm") and self.public:
            return self._phm_blocked("explain_alert", args)
        a = self.assets
        if a is None or dataset not in a.datasets():
            return self._out("explain_alert", args, {"error": f"no demo data for {dataset}"}, "")
        al = a.load(dataset)["alerts"]
        r = al[al["alert_id"] == alert_id]
        if r.empty:
            return self._out("explain_alert", args,
                             {"error": f"no alert {alert_id} in the {dataset} demo data"}, "")
        r = r.iloc[0]
        matched = r["outcome"] == "matched"
        return self._out("explain_alert", args, {
            "alert_id": alert_id, "detector": r["detector"], "tool": r["tool"],
            "start_time_units": round(float(r["start"])),
            "outcome": ("warned before a shutdown" if matched else "false alert (no shutdown "
                        "followed in the window)" if r["outcome"] in ("background",
                                                                      "in_event_window")
                        else "not judged"),
            "lead_time_units": round(float(r["lead"])) if matched else None,
            "fault": r["fault"] if matched else None,
            "top_channels": [c.strip() for c in str(r["top_channels"] or "").split(",") if c],
            "channel_note": "largest deviations at the alert; associated with it, not shown to "
                            "cause it"}, f"demo assets ({dataset})")
