"""Typed config: default.yaml plus an optional overlay (deep-merged), with a stable hash."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[2]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Paths(_Strict):
    raw: str = "data/raw"
    interim: str = "data/interim"
    sealed: str = "data/sealed"
    synthetic: str = "data/synthetic"
    outputs: str = "outputs"
    protocol_dir: str = "config"          # protocol.yaml / protocol.lock live here
    access_log: str = "outputs/access_log.jsonl"


class Channels(_Strict):
    core: list[str]
    extra: list[str]

    @property
    def all(self) -> list[str]:
        return [*self.core, *self.extra]


class ActiveMask(_Strict):
    column: str = "FIXTURESHUTTERPOSITION"
    value: float = 1


class LeadBuckets(_Strict):
    safe_stop: float = 1800
    lot_boundary: float = 3600


class Budgets(_Strict):
    unmatched_per_1000: float = 1.0
    occupancy: float = 0.05
    secondary: list[float] = [0.5, 2.0]


class Practical(_Strict):  # PLAN A6, [proposed]
    recall_gain_over_m0: float = 0.10
    median_lead_min: float = 1800
    coverage_min: float = 0.80
    value_positive: bool = True


class Protocol(_Strict):
    delta: float
    W: float
    H: float
    L: float
    R: float
    G: float
    merge_gap: float = 3600
    cotime_gap: float
    min_coverage: float = 0.8
    event_min_coverage: float = 0.8
    gap_factor: float = 5
    persistence: int = 3
    # Gate 1 rules (2026-11-18). Defaults = the pre-Gate-1 behaviour; default.yaml sets the
    # decided values. recovery_rule: "every_restart" (gap OR shutter transition into active)
    # or "gap_only" (data gap only). event_anchor: "fault" (precursor window ends at the fault
    # time; silent events are inside_gap) or "last_row" (window ends at the last sensor row
    # before the fault when silence <= H). close_on_context: recipe/step changes close alerts.
    recovery_rule: Literal["every_restart", "gap_only"] = "every_restart"
    event_anchor: Literal["fault", "last_row"] = "fault"
    close_on_context: bool = True
    lead_buckets: LeadBuckets = LeadBuckets()
    h_cap_factor: float = 100       # H = min(h_cap_factor * W, 0.25 * median inter-episode)
    budgets: Budgets = Budgets()
    practical: Practical = Practical()
    small_sample: bool = False
    derived: dict = {}              # provenance written by protocol.py


class BConfig(_Strict):
    support_bins: int = 100
    support_runs: int = 5


class Models(_Strict):
    B: BConfig = BConfig()


class Smoke(_Strict):
    threshold: float = 3.0
    train_fraction: float = 0.6


class AnalysisExtra(_Strict):
    """Optional exploratory analyses (PLAN Phase 4 TL cold-start; Phase 6b A3, A4, B2, B4)."""
    a3_permutation: bool = True     # A3 permutation importance for I (needs models/I.pkl)
    a4_movers: bool = True          # A4 early vs late movers
    b2_classifier: bool = True      # B2 fault-type classifier
    b4_xcorr: bool = True           # B4 flow vs pressure lagged cross-correlation
    coldstart: bool = True          # TL cold-start experiment (`etchguard coldstart`)
    coldstart_days: list[float] = [1, 3, 7]   # days of fit-slice data; "full" is always added
    coldstart_holdout: int = 4      # evaluable tools held out from pretraining
    coldstart_epochs: int = 30      # pretrain / AE-own epochs (plan: <= 30)
    day_units: float = 86_400       # raw time units per day (approx. s)
    a3_repeats: int = 10
    b4_max_lag: int = 20            # bins
    min_class_n: int = 3            # B2: classes with fewer single-type events are dropped
    bootstrap_reps: int = 1000
    seed: int = 42


class Config(_Strict):
    data_mode: str = "REAL"
    paths: Paths = Paths()
    channels: Channels
    active_mask: ActiveMask = ActiveMask()
    protocol: Protocol
    models: Models = Models()
    smoke: Smoke = Field(default_factory=Smoke)
    sensor_groups: dict[str, list[str]] = {}
    analysis_extra: AnalysisExtra = Field(default_factory=AnalysisExtra)

    @property
    def protocol_dir(self) -> Path:
        return ROOT / self.paths.protocol_dir

    def path(self, name: str) -> Path:
        return ROOT / getattr(self.paths, name)

    def hash(self) -> str:
        blob = json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]


def _deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        both = isinstance(v, dict) and isinstance(out.get(k), dict)
        out[k] = _deep_merge(out[k], v) if both else v
    return out


def load_config(overlay: str | Path | None = None, default: str | Path | None = None,
                use_protocol: bool = True) -> Config:
    """default.yaml + overlay; then, if <protocol_dir>/protocol.yaml exists, its frozen protocol."""
    default = Path(default) if default else ROOT / "config" / "default.yaml"
    data = yaml.safe_load(default.read_text()) or {}
    if overlay and Path(overlay).resolve() != default.resolve():
        data = _deep_merge(data, yaml.safe_load(Path(overlay).read_text()) or {})
    cfg = Config.model_validate(data)
    pfile = cfg.protocol_dir / "protocol.yaml"
    if use_protocol and pfile.exists():
        frozen = yaml.safe_load(pfile.read_text())
        data = _deep_merge(data, {"protocol": frozen["protocol"]})
        cfg = Config.model_validate(data)
    return cfg


def protocol_hash(protocol: Protocol) -> str:
    blob = json.dumps(protocol.model_dump(mode="json"), sort_keys=True).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
