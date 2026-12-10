"""End-to-end smoke run on synthetic data: bins -> B -> alerts -> metrics -> run bundle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from etchguard import bundle
from etchguard.alerts import run_alerts
from etchguard.config import ROOT, Config
from etchguard.evaluate import EvalParams, match, metrics, occupancy
from etchguard.events import build_episodes, read_fault_files
from etchguard.features import compute_bins
from etchguard.models.robust_z import RobustZ
from etchguard.split import apply_event_recovery, event_eligibility, smoke_split
from etchguard.synthetic import SynthSpec, write

SCORE_KEEP = ["tool", "decision_time", "bin_start", "partition", "status", "score", "support_level",
              "segment_id", "stage", "recipe", "recipe_step", "coverage",
              "FLOWCOOLPRESSURE__med", "FLOWCOOLFLOWRATE__med"]


def load_raw_dir(train_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sensor_files = sorted(train_dir.glob("*_DC_train.csv"))
    fault_files = sorted((train_dir / "train_faults").glob("*_train_fault_data.csv"))
    if not sensor_files or not fault_files:
        raise FileNotFoundError(f"no sensor/fault CSVs under {train_dir}")
    sensors = pd.concat([pd.read_csv(f, dtype={"Tool": "str", "stage": "str", "Lot": "str",
                                               "recipe": "str"}) for f in sensor_files],
                        ignore_index=True)
    return sensors, read_fault_files(fault_files)


def run_smoke(cfg: Config, *, synth_dir: Path | None = None, out_root: Path | None = None,
              spec: SynthSpec | None = None) -> Path:
    synth_dir = Path(synth_dir or ROOT / cfg.paths.synthetic)
    out_root = Path(out_root or ROOT / cfg.paths.outputs)
    if not (synth_dir / "truth.json").exists():
        write(synth_dir, spec or SynthSpec())
    p = cfg.protocol
    sensors, faults = load_raw_dir(synth_dir / "train")
    sensor_times = {t: np.sort(g["time"].to_numpy(dtype=float)) for t, g in
                    sensors.groupby("Tool")}

    bins = compute_bins(sensors, cfg)
    episodes, counts = build_episodes(faults, sensor_times, merge_gap=p.merge_gap,
                                      cotime_gap=p.cotime_gap, delta=p.delta,
                                      gap_factor=p.gap_factor, R=p.R,
                                      anchor=p.event_anchor, H=p.H)
    bins = apply_event_recovery(bins, episodes, p.R)
    bins, bounds = smoke_split(bins, episodes, cfg)
    episodes = event_eligibility(episodes, bins, bounds, cfg)

    model = RobustZ(cfg.channels.all, cfg.models.B.support_bins, cfg.models.B.support_runs)
    model.fit(bins[bins["ref_slice"].notna()], cfg)
    scores = model.score(bins)
    scored = bins.drop(columns=["status"]).join(scores[["score", "status", "support_level"]])

    val = scored[scored["partition"] == "validation"]
    alerts = run_alerts(val, cfg.smoke.threshold, p.persistence, p.close_on_context)
    ev = EvalParams(L=p.L, H=p.H, R=p.R, W=p.W, safe_stop=p.lead_buckets.safe_stop,
                    lot_boundary=p.lead_buckets.lot_boundary)
    val_eps = episodes[episodes["partition"] == "validation"]
    part_end = {t: b["validation"][1] for t, b in bounds.items()}
    al, ep = match(alerts, val_eps, ev, part_end)
    occ = occupancy(val, al, val_eps, ev)
    m = metrics(al, ep, occ, ev)

    explain = model.explain(val[val["status"] == "ok"].tail(2000))
    run_id = bundle.new_run_id("smoke")
    return bundle.write_bundle(
        out_root, run_id,
        tables={"scores": scored[SCORE_KEEP], "alerts": al, "episodes": episodes,
                "episodes_validation": ep, "event_counts": counts, "explain_sample": explain},
        jsons={"metrics": {"split": "validation", "detector": model.id,
                           "threshold": cfg.smoke.threshold, "B": m},
               "config": cfg.model_dump(mode="json")},
        meta={"data_mode": cfg.data_mode, "config_hash": cfg.hash(), "detectors": [model.id],
              "kind": "smoke"},
    )
