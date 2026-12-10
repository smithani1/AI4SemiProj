"""Seeded synthetic data in the PHM 2018 schema, with known answers in truth.json.

What is injected (all documented in truth.json):
- per tool, a power-law flow-pressure relation P = p0 + k * Q**n + step offset (+ noise);
- normal recipe switches (6 recipes x 4 steps), 2 stages alternating per lot;
- three fault types with distinct signatures:
    "FlowCool Pressure Dropped Below Limit": pressure falls below its flow-predicted value;
    "Flowcool Pressure Too High Check Flowcool Pump": pressure rises with flow steady, or abrupt
        (no precursor) for about half of these events;
    "Flowcool leak": flow drops first, then pressure falls below its flow-predicted value;
- a shutdown (no rows) after every fault, then a restart pressure transient;
- duplicate and near-duplicate fault rows, one fault before sensor start, one fault inside a gap;
- random data gaps; FSP values {0, 1, 2, 3, 255}; FSP missing on one tool; one constant channel.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DROPPED = "FlowCool Pressure Dropped Below Limit"
TOO_HIGH = "Flowcool Pressure Too High Check Flowcool Pump"
LEAK = "Flowcool leak"
FAULT_NAMES = (DROPPED, TOO_HIGH, LEAK)
# Raw fault_name variants that mean a known fault (decided 2026-11-13, PLAN Section 2). The raw
# name is kept in faults.parquet and reported by the audit; labels use the canonical name.
#   "... [NoWaferID]": 1 row on 03M02 in the real PHM 2018 train set; same shutdown message,
#   logged without a wafer id.
FAULT_NAME_ALIASES = {f"{TOO_HIGH} [NoWaferID]": TOO_HIGH}


def canonical_fault_names(names: pd.Series) -> pd.Series:
    """Map known raw variants to their canonical fault name; unknown names pass through
    unchanged (the audit stops on them)."""
    return names.replace(FAULT_NAME_ALIASES)

SENSOR_COLUMNS = [
    "time", "Tool", "stage", "Lot", "runnum", "recipe", "recipe_step",
    "IONGAUGEPRESSURE", "ETCHBEAMVOLTAGE", "ETCHBEAMCURRENT", "ETCHSUPPRESSORVOLTAGE",
    "ETCHSUPPRESSORCURRENT", "FLOWCOOLFLOWRATE", "FLOWCOOLPRESSURE", "ETCHGASCHANNEL1READBACK",
    "ETCHPBNGASREADBACK", "FIXTURETILTANGLE", "ROTATIONSPEED", "ACTUALROTATIONANGLE",
    "FIXTURESHUTTERPOSITION", "ETCHSOURCEUSAGE", "ETCHAUXSOURCETIMER", "ETCHAUX2SOURCETIMER",
    "ACTUALSTEPDURATION",
]
EXTRA_LEVELS = {  # channel: (low, high) range of per-recipe-step levels
    "IONGAUGEPRESSURE": (1e-4, 5e-4),
    "ETCHBEAMVOLTAGE": (400.0, 900.0),
    "ETCHBEAMCURRENT": (150.0, 400.0),
    "ETCHSUPPRESSORVOLTAGE": (200.0, 600.0),
    "ETCHSUPPRESSORCURRENT": (0.5, 3.0),
    "ETCHGASCHANNEL1READBACK": (10.0, 60.0),
    "ETCHPBNGASREADBACK": (2.0, 12.0),
}


@dataclass(frozen=True)
class SynthSpec:
    n_tools: int = 6
    duration: int = 720_000
    events_per_tool: int = 12
    short_tools: int = 1          # last N tools: 1/4 duration, 3 events (train-only pool)
    delta: int = 4
    n_recipes: int = 6
    n_steps: int = 4
    seed: int = 42
    # Real-data robustness variants (all off by default; they draw from a separate RNG stream, so
    # default output is unchanged):
    time_jitter: float = 0.0      # sd of float jitter added to each row time (time units)
    fsp_nan_frac: float = 0.0     # fraction of rows with FIXTURESHUTTERPOSITION = NaN (scattered)
    znorm: bool = False           # Z-normalise every sensor channel per tool (except FSP)
    recipe_zipf: float = 0.0      # > 0: recipe popularity ~ rank**-recipe_zipf (sparse tail)
    pre_fault_gap: tuple[float, float] = (0.0, 0.0)  # rows missing in [ev - U(lo, hi), ev)
    pre_fault_gap_frac: float = 0.0                  # share of events with such a gap


def _tool_id(i: int) -> str:
    return f"S{i + 1:02d}_M01"  # "S" marks synthetic tools


def _build_tool(i: int, spec: SynthSpec, rng: np.random.Generator):
    tool = _tool_id(i)
    d = spec.delta
    R, S = spec.n_recipes, spec.n_steps
    dur = rng.uniform(600, 1200, size=(R, S))
    q_rs = rng.uniform(6.0, 10.0, size=(R, S))
    p_off = rng.uniform(-0.2, 0.2, size=(R, S))
    n_exp = float(rng.uniform(1.2, 1.8))
    p0 = 2.0
    k = 10.0 / 8.0**n_exp
    levels = {c: rng.uniform(lo, hi, size=(R, S)) for c, (lo, hi) in EXTRA_LEVELS.items()}
    tilt = rng.uniform(0, 45, size=R)
    rot = rng.uniform(5, 20, size=R)

    # events: spread over the timeline with jitter
    base = np.linspace(30_000, spec.duration - 30_000, spec.events_per_tool)
    ev_times = np.sort((base + rng.uniform(-8_000, 8_000, size=base.size)).astype(int))
    events = []
    for t_ev in ev_times:
        name = FAULT_NAMES[rng.choice(3, p=[0.35, 0.30, 0.35])]
        precursor = not (name == TOO_HIGH and rng.random() < 0.5)
        lead = float(rng.uniform(1500, 5000)) if precursor else 0.0
        events.append({"tool": tool, "time": int(t_ev), "fault_name": name,
                       "precursor": precursor, "onset": int(t_ev - lead)})

    recipe_p = None
    if spec.recipe_zipf > 0:
        w = np.arange(1, R + 1, dtype=float) ** -spec.recipe_zipf
        recipe_p = w / w.sum()
    blocks = []  # (start, stop, recipe, step, stage, lot, runnum, fsp)
    restarts = []
    t, runnum, lot = 0, 0, 0
    ev_iter = iter(events)
    nxt = next(ev_iter, None)

    def emit(a, b, *meta):
        if b > a:
            blocks.append((a, b, *meta))

    while t < spec.duration:
        if runnum % 4 == 0:
            lot += 1
        stage = "1" if lot % 2 else "2"
        r = int(rng.integers(R)) if recipe_p is None else int(rng.choice(R, p=recipe_p))
        runnum += 1
        shut = False
        for s in range(S):
            seg_end = t + int(dur[r, s] + rng.uniform(-40, 40))
            if nxt is not None and t <= nxt["time"] < seg_end:
                emit(t, nxt["time"], r, s, stage, lot, runnum, 1)
                shut = True
                break
            emit(t, seg_end, r, s, stage, lot, runnum, 1)
            t = seg_end
        if not shut:
            idle_end = t + int(rng.uniform(40, 160))
            fsp_idle = int(rng.choice([0, 0, 0, 2, 3]))
            if nxt is not None and t <= nxt["time"] < idle_end:
                emit(t, nxt["time"], r, 0, stage, lot, runnum, fsp_idle)
                shut = True
            else:
                emit(t, idle_end, r, 0, stage, lot, runnum, fsp_idle)
                t = idle_end
        if shut:
            t = nxt["time"] + int(rng.uniform(2_000, 6_000))
            t -= t % d
            restarts.append(t)
            nxt = next(ev_iter, None)

    parts = []
    for a, b, r, s, stage, lt, rn, fsp in blocks:
        a0 = a + (-a % d)
        times = np.arange(a0, b, d, dtype=np.int64)
        if times.size == 0:
            continue
        parts.append(pd.DataFrame({
            "time": times, "r": r, "s": s, "stage": stage, "Lot": f"L{lt:05d}",
            "runnum": rn, "fsp": fsp, "step_start": a0,
        }))
    df = pd.concat(parts, ignore_index=True)
    n = len(df)
    tt = df["time"].to_numpy().astype(float)
    r_ix, s_ix = df["r"].to_numpy(), df["s"].to_numpy()
    active = df["fsp"].to_numpy() == 1

    q = np.where(active, q_rs[r_ix, s_ix], 5.0) + rng.normal(0, 0.05, n)
    p_extra = np.zeros(n)
    for ev in events:
        if not ev["precursor"]:
            continue
        a, b = ev["onset"], ev["time"]
        m = (tt >= a) & (tt < b)
        frac = ((tt[m] - a) / (b - a)) ** 1.5
        if ev["fault_name"] == DROPPED:
            p_extra[m] -= 1.2 * frac
        elif ev["fault_name"] == TOO_HIGH:
            p_extra[m] += 1.2 * frac
        else:  # leak: flow first, pressure later
            q[m] -= 0.6 * frac
            lead = b - a
            frac2 = np.clip((tt[m] - (a + 0.4 * lead)) / (0.6 * lead), 0, 1) ** 1.5
            p_extra[m] -= 1.0 * frac2
    q = np.clip(q, 0.1, None)
    p = p0 + k * q**n_exp + np.where(active, p_off[r_ix, s_ix], 0.0) + p_extra
    p += rng.normal(0, 0.08, n)
    for rt in restarts:
        m = (tt >= rt) & (tt < rt + 400)
        p[m] -= 2.0 * np.exp(-(tt[m] - rt) / 80.0)

    out = pd.DataFrame({"time": df["time"], "Tool": tool, "stage": df["stage"], "Lot": df["Lot"],
                        "runnum": df["runnum"], "recipe": [f"R{x}" for x in r_ix],
                        "recipe_step": s_ix + 1})
    for c, lv in levels.items():
        out[c] = lv[r_ix, s_ix] * (1 + rng.normal(0, 0.01, n))
    out["FLOWCOOLFLOWRATE"] = q
    out["FLOWCOOLPRESSURE"] = p
    out["FIXTURETILTANGLE"] = tilt[r_ix] + rng.normal(0, 0.01, n)
    out["ROTATIONSPEED"] = 10.0 if i == 0 else rot[r_ix]  # constant channel on tool 0
    out["ACTUALROTATIONANGLE"] = (tt * out["ROTATIONSPEED"].to_numpy()) % 360
    fsp = df["fsp"].to_numpy().astype(float)
    glitch = rng.random(n) < 5e-4
    fsp[glitch & active] = 255
    out["FIXTURESHUTTERPOSITION"] = fsp
    out["ETCHSOURCEUSAGE"] = np.cumsum(active) * 0.01
    out["ETCHAUXSOURCETIMER"] = np.cumsum(active) * d
    out["ETCHAUX2SOURCETIMER"] = np.cumsum(active) * d * 0.5
    out["ACTUALSTEPDURATION"] = tt - df["step_start"].to_numpy()

    # random data gaps away from events
    keep = np.ones(n, bool)
    ev_t = np.array([e["time"] for e in events])
    gaps = []
    tries = 0
    while len(gaps) < 2 and tries < 10_000:  # cap: short timelines may have no room for a gap
        tries += 1
        g0 = float(rng.uniform(10_000, spec.duration - 10_000))
        if np.min(np.abs(ev_t - g0)) < 10_000:
            continue
        g1 = g0 + float(rng.uniform(300, 2_000))
        gaps.append((g0, g1))
        keep &= ~((tt >= g0) & (tt < g1))
    ineligible = None
    if i == 2 and len(events) > 4:  # one fault that happens while data is missing
        e = events[4]
        keep &= ~((tt >= e["time"] - 1_500) & (tt < e["time"]))
        ineligible = e["time"]
    if i == 2:  # FSP missing on one tool for a stretch
        miss = (tt >= 100_000) & (tt < 120_000)
        out.loc[miss, "FIXTURESHUTTERPOSITION"] = np.nan
    out = out.loc[keep].reset_index(drop=True)[SENSOR_COLUMNS]
    out = _variants(out, events, spec, i)

    # fault rows: duplicates and near-duplicates
    rows = []
    for e in events:
        rows.append((e["time"], e["fault_name"], tool))
        u = rng.random()
        if u < 0.3:
            rows.append((e["time"], e["fault_name"], tool))  # exact duplicate
        elif u < 0.5:
            rows.append((e["time"] + int(rng.uniform(4, 600)), e["fault_name"], tool))
    if i == 1:
        rows.append((int(out["time"].iloc[0]) - 5_000, TOO_HIGH, tool))  # before sensor start
    faults = pd.DataFrame(rows, columns=["time", "fault_name", "Tool"]).sort_values("time")

    truth = {
        "tool": tool,
        "flow_pressure": {"p0": p0, "k": k, "n": n_exp, "sign": 1},
        "events": events,
        "restarts": restarts,
        "gaps": gaps,
        "fault_inside_gap_time": ineligible,
        "constant_channels": ["ROTATIONSPEED"] if i == 0 else [],
    }
    return out, faults.reset_index(drop=True), truth


def _variants(out: pd.DataFrame, events: list[dict], spec: SynthSpec, i: int) -> pd.DataFrame:
    """Real-data robustness variants (see SynthSpec). Uses its own RNG stream."""
    if not (spec.time_jitter or spec.fsp_nan_frac or spec.znorm or spec.pre_fault_gap_frac):
        return out
    rng = np.random.default_rng([spec.seed, 7919, i])
    out = out.copy()
    if spec.pre_fault_gap_frac > 0:
        tt = out["time"].to_numpy(dtype=float)
        keep = np.ones(len(out), bool)
        for e in events:
            if rng.random() < spec.pre_fault_gap_frac:
                g = float(rng.uniform(*spec.pre_fault_gap))
                keep &= ~((tt >= e["time"] - g) & (tt < e["time"]))
                e["pre_fault_gap"] = g
        out = out.loc[keep].reset_index(drop=True)
    if spec.time_jitter > 0:
        t = out["time"].to_numpy(dtype=float) + rng.normal(0, spec.time_jitter, len(out))
        out["time"] = t
        out = out.sort_values("time", kind="stable").reset_index(drop=True)
    if spec.fsp_nan_frac > 0:
        m = rng.random(len(out)) < spec.fsp_nan_frac
        out.loc[m, "FIXTURESHUTTERPOSITION"] = np.nan
    if spec.znorm:
        for c in SENSOR_COLUMNS[7:]:
            if c == "FIXTURESHUTTERPOSITION":
                continue
            x = out[c].astype(float)
            sd = x.std()
            out[c] = (x - x.mean()) / (sd if sd > 0 else 1.0)
    return out


SIGNATURES = {
    DROPPED: "pressure falls below its flow-predicted value; flow steady",
    TOO_HIGH: "pressure rises with flow steady; about half the events are abrupt (no precursor)",
    LEAK: "flow drops first, then pressure falls below its flow-predicted value",
}


def generate(spec: SynthSpec | None = None):
    """Return (sensors_by_tool, faults_by_tool, truth). Pure; writes nothing."""
    spec = spec or SynthSpec()
    rng = np.random.default_rng(spec.seed)
    sensors, faults, truths = {}, {}, []
    for i in range(spec.n_tools):
        sp = spec
        if i >= spec.n_tools - spec.short_tools:
            from dataclasses import replace
            sp = replace(spec, duration=spec.duration // 4, events_per_tool=3)
        s, f, t = _build_tool(i, sp, rng)
        sensors[t["tool"]] = s
        faults[t["tool"]] = f
        truths.append(t)
    truth = {"spec": spec.__dict__, "signatures": SIGNATURES, "tools": truths}
    return sensors, faults, truth


TTF_COLUMNS = [f"TTF_{n}" for n in FAULT_NAMES]


def ttf_table(times: np.ndarray, faults: pd.DataFrame) -> pd.DataFrame:
    """Time-to-next-fault per type for each sensor time (NaN after the last fault)."""
    out = pd.DataFrame({"time": times})
    for name, col in zip(FAULT_NAMES, TTF_COLUMNS, strict=True):
        ft = np.sort(faults.loc[faults["fault_name"] == name, "time"].to_numpy(dtype=float))
        j = np.searchsorted(ft, times, side="left")
        nxt = np.where(j < ft.size, ft[np.clip(j, 0, max(ft.size - 1, 0))] if ft.size else np.nan,
                       np.nan)
        out[col] = nxt - times
    return out


def write(out_dir: str | Path, spec: SynthSpec | None = None, sealed_dir: str | Path | None =
          None, sealed_fraction: float = 0.2, sealed_tools: int = 3,
          ttf_dir: str | None = None) -> Path:
    """Write train CSVs (+ truth.json). If sealed_dir is given, the last `sealed_fraction` of the
    first `sealed_tools` tools' timelines is moved there, DASHlink-style: sensor CSVs plus a
    ground-truth TTF table per tool. Those faults are removed from the train fault files.
    If ttf_dir is given (e.g. "train_ttf" or the PDF's "train_tff"), per-tool TTF tables are
    written to train/<ttf_dir>/<tool>_DC_train.csv (same filename as the sensor file, as in the
    real data)."""
    spec = spec or SynthSpec()
    out = Path(out_dir)
    (out / "train" / "train_faults").mkdir(parents=True, exist_ok=True)
    sensors, faults, truth = generate(spec)
    sealed = {}
    for k, (tool, df) in enumerate(sensors.items()):
        f = faults[tool]
        if sealed_dir is not None and k < sealed_tools:
            cut = float(df["time"].max()) * (1 - sealed_fraction)
            sealed[tool] = (df[df["time"] > cut], f[f["time"] > cut], cut)
            df, f = df[df["time"] <= cut], f[f["time"] <= cut]
            truth["tools"][k]["sealed_after"] = cut
        df.to_csv(out / "train" / f"{tool}_DC_train.csv", index=False)
        f.to_csv(out / "train" / "train_faults" / f"{tool}_train_fault_data.csv", index=False)
        if ttf_dir is not None:
            (out / "train" / ttf_dir).mkdir(exist_ok=True)
            ttf_table(df["time"].to_numpy(dtype=float), f).to_csv(
                out / "train" / ttf_dir / f"{tool}_DC_train.csv", index=False)
    if sealed:
        sd = Path(sealed_dir)
        (sd / "test").mkdir(parents=True, exist_ok=True)
        (sd / "ground_truth").mkdir(parents=True, exist_ok=True)
        for tool, (df, f, _) in sealed.items():
            df.to_csv(sd / "test" / f"{tool}_DC_test.csv", index=False)
            ttf_table(df["time"].to_numpy(dtype=float), f).to_csv(
                sd / "ground_truth" / f"{tool}_DC_groundtruth.csv", index=False)
    (out / "truth.json").write_text(json.dumps(truth, indent=2, default=float))
    return out
