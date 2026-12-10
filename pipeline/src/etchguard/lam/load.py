"""Load the LAM 9600 metal etch MACHINE data into a tidy table.

Source: https://www.eigenvector.com/data/Etch/index.html (Wise et al., J. Chemometrics 13,
1999). Each .mat file holds one MATLAB struct with fields INFORMATION, calibration (normal
wafers, cell array of samples x variables), calib_names, test (faulty wafers), test_names,
fault_names and variables. Wafer names look like "l2901.txm": experiment 29, wafer 01.
Raw files stay on PACE (see data/lam9600/TERMS.md).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data" / "lam9600" / "raw"
MACHINE_FILE = "MACHINE_Data.mat"
STRUCT_KEY = {"MACHINE_Data.mat": "LAMDATA", "RFM_DATA.mat": "RFMDATA", "OES_DATA.mat": "OESDATA"}
NORMAL = "normal"
TIDY_COLUMNS = ["wafer_id", "experiment", "wafer_no", "label", "fault_name", "t", "variable",
                "value"]


def _strings(arr) -> list[str]:
    return [str(x).strip() for x in np.asarray(arr).ravel()]


def parse_name(name: str) -> tuple[str, int, int]:
    """'l2915.txm' -> ('l2915', 29, 15)."""
    stem = name.strip().split(".")[0]
    return stem, int(stem[1:3]), int(stem[3:5])


def read_struct(path: str | Path) -> dict:
    """Return the struct fields of one LAM .mat file as plain Python objects."""
    from scipy.io import loadmat

    path = Path(path)
    mat = loadmat(path)
    key = STRUCT_KEY.get(path.name) or next(k for k in mat if not k.startswith("__"))
    s = mat[key][0, 0]
    out = {
        "variables": _strings(s["variables"]),
        "calibration": [np.asarray(c, dtype=float) for c in s["calibration"].ravel()],
        "calib_names": _strings(s["calib_names"]),
        "test": [np.asarray(c, dtype=float) for c in s["test"].ravel()],
        "test_names": _strings(s["test_names"]),
        "fault_names": _strings(s["fault_names"]),
    }
    return out


def wafers_from_struct(st: dict) -> list[dict]:
    """One dict per wafer: id, experiment, wafer_no, label, fault_name, data (T x V)."""
    wafers = []
    for data, name in zip(st["calibration"], st["calib_names"], strict=True):
        wid, exp, no = parse_name(name)
        wafers.append(dict(wafer_id=wid, experiment=exp, wafer_no=no, label=NORMAL,
                           fault_name="", data=data))
    for data, name, fault in zip(st["test"], st["test_names"], st["fault_names"], strict=True):
        wid, exp, no = parse_name(name)
        wafers.append(dict(wafer_id=wid, experiment=exp, wafer_no=no, label="fault",
                           fault_name=fault, data=data))
    return sorted(wafers, key=lambda w: (w["experiment"], w["wafer_no"]))


def tidy(wafers: list[dict], variables: list[str]) -> pd.DataFrame:
    """Long table: wafer id, experiment, label, fault name, time index, variable, value."""
    parts = []
    for w in wafers:
        d = w["data"]
        t_len, n_var = d.shape
        parts.append(pd.DataFrame({
            "wafer_id": w["wafer_id"], "experiment": w["experiment"], "wafer_no": w["wafer_no"],
            "label": w["label"], "fault_name": w["fault_name"],
            "t": np.repeat(np.arange(t_len), n_var),
            "variable": np.tile(np.asarray(variables, dtype=object), t_len),
            "value": d.ravel(),
        }))
    return pd.concat(parts, ignore_index=True)[TIDY_COLUMNS]


def load_machine(raw_dir: str | Path = RAW_DIR) -> tuple[list[dict], list[str]]:
    st = read_struct(Path(raw_dir) / MACHINE_FILE)
    return wafers_from_struct(st), st["variables"]


def load_machine_tidy(raw_dir: str | Path = RAW_DIR) -> pd.DataFrame:
    wafers, variables = load_machine(raw_dir)
    return tidy(wafers, variables)
