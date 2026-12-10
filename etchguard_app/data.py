"""Data access for the EtchGuard app. Reads results/final_results.json and app/assets/ only.

ETCHGUARD_PUBLIC=1 (public mode): only the results file and app/assets/public/ (synthetic) are
ever opened. PHM traces, per-bin PHM scores and fault times live in app/assets/local/ and are
refused in public mode.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("ETCHGUARD_RESULTS", ROOT / "results" / "final_results.json"))
ASSETS = Path(os.environ.get("ETCHGUARD_ASSETS", ROOT / "app" / "assets"))
DETECTORS = ["M0", "E", "C", "AE", "I"]
DETECTOR_LABELS = {"M0": "M0: fixed pressure limit", "E": "E: PCA model of normal behaviour",
                   "C": "C: physics model (locked winner)", "AE": "AE: autoencoder",
                   "I": "I: supervised classifier (reference)"}
DETECTOR_INFO = {
    "M0": ("Fixed limit on pressure (like the tool's own alarm)", "Module 5 (control limits)"),
    "E": ("PCA model of normal behaviour (T² and SPE)", "Module 2 (PCA monitoring)"),
    "C": ("Physics: pressure predicted from flow, alarm on the gap", "Module 10 (physics)"),
    "AE": ("Autoencoder on sensor windows", "Modules 4, 9 (deep learning)"),
    "I": ("Supervised classifier trained on labels (reference)", "Module 4 (supervised)"),
}
DATASET_LABELS = {"synthetic": "Synthetic (planted faults)",
                  "phm_validation": "PHM 2018, validation", "phm_test": "PHM 2018, locked test"}
COMPARE_DETECTORS = [*DETECTORS, "B", "kNN"]
BUDGET_PER_1000 = 1.0  # pre-registered alarm budget (PLAN.md): 1 unmatched alert per 1,000 bins


def public() -> bool:
    return os.environ.get("ETCHGUARD_PUBLIC", "0") == "1"


@lru_cache(maxsize=2)
def _results(path: str, mtime_ns: int) -> dict:
    return json.loads(Path(path).read_text())


def results() -> dict:
    """The results file; re-read automatically when scripts/build_final_results.py rewrites it."""
    p = Path(RESULTS)
    return _results(str(p), p.stat().st_mtime_ns) if p.exists() else {}


results.cache_clear = _results.cache_clear  # type: ignore[attr-defined]


def _scope(dataset: str) -> str:
    return "public" if dataset == "synthetic" else "local"


def _dir(dataset: str) -> Path:
    if _scope(dataset) == "local" and public():
        raise PermissionError("PHM data is not available in public mode")
    return ASSETS / _scope(dataset) / dataset


def datasets() -> list[str]:
    names = ["synthetic"] if public() else ["synthetic", "phm_validation", "phm_test"]
    return [d for d in names if (ASSETS / _scope(d) / d / "meta.json").exists()]


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    d = Path(path)
    tr = pd.read_parquet(d / "traces.parquet")
    return {"meta": json.loads((d / "meta.json").read_text()),
            "traces": {t: g.reset_index(drop=True) for t, g in tr.groupby("tool", sort=False)},
            "alerts": pd.read_parquet(d / "alerts.parquet"),
            "events": pd.read_parquet(d / "events.parquet")}


def load(dataset: str) -> dict:
    """Demo assets for one dataset: meta, traces (dict tool -> frame), alerts, events."""
    return _load(str(_dir(dataset)))


load.cache_clear = _load.cache_clear  # type: ignore[attr-defined]


def tools(dataset: str) -> list[str]:
    return list(load(dataset)["meta"]["tools"]) if dataset in datasets() else []


def trace(dataset: str, tool: str) -> pd.DataFrame:
    tr = load(dataset)["traces"]
    return tr.get(tool, next(iter(tr.values())).iloc[:0])


def time_span(dataset: str, tool: str) -> tuple[float, float]:
    t = trace(dataset, tool)["decision_time"]
    return (float(t.min()), float(t.max())) if len(t) else (0.0, 1.0)
