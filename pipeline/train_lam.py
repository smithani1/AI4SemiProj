"""Train and score the wafer-level detectors on LAM 9600 (M0 limits, E = PCA, AE = autoencoder).

Get MACHINE_Data.mat from https://www.eigenvector.com/data/Etch/ and put it in data/lam9600/raw/.

    python train_lam.py

Steps: per-wafer features (mean, std, min, max, slope of 19 sensors) -> normal wafers split
60/20/20 by time within each experiment -> center by experiment, fit on train normals ->
threshold on validation normals (false-alarm rate <= 5%) -> score test normals and all faulty wafers.
"""

import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from etchguard.lam import fdc  # noqa: E402
from etchguard.lam.load import load_machine  # noqa: E402

cfg = yaml.safe_load((HERE / "config" / "lam9600.yaml").read_text())
wafers, variables = load_machine(HERE / cfg["raw_dir"])

# keep the etch steps; drop wafers too short for std/slope
step = variables.index("Step Number")
kept = []
for w in wafers:
    d = w["data"][np.isin(w["data"][:, step], cfg["etch_steps"])]
    if d.shape[0] >= cfg["min_samples"]:
        kept.append({**w, "data": d})

use = [v for v in variables if v not in cfg["exclude_variables"]]
table = fdc.feature_table(kept, variables, use)
table["split"] = fdc.assign_split(table, cfg["split"])
X = table[fdc.feature_names(use)].to_numpy(float)
exp, sp = table["experiment"].to_numpy(), table["split"].to_numpy()
faulty = (table["label"] != "normal").to_numpy()
train, val = sp == "train", sp == "validation"
test_normal = (sp == "test") & ~faulty

Z = fdc.ExperimentScaler().fit(X[train], exp[train]).transform(X, exp)

d = cfg["detectors"]
models = {
    "M0": fdc.M0Limits(),
    "E": fdc.PCAMonitor(variance=d["E"]["variance"]),
    "AE": fdc.DenseAE(hidden=d["AE"]["hidden"], epochs=d["AE"]["epochs"], lr=d["AE"]["lr"],
                      weight_decay=d["AE"]["weight_decay"], seed=cfg["seed"]),
}
print(f"{len(table)} wafers: {int(train.sum())} train, {int(val.sum())} validation, "
      f"{int(test_normal.sum())} test normal, {int(faulty.sum())} faulty\n")
for name, m in models.items():
    s = m.fit(Z[train]).score(Z)
    thr = fdc.threshold_at_far(s[val], cfg["threshold_rule"]["max_val_false_alarm_rate"])
    alarm = s > thr
    print(f"{name:3s} faulty caught {int((alarm & faulty).sum())}/{int(faulty.sum())}   "
          f"normals flagged {int((alarm & test_normal).sum())}/{int(test_normal.sum())}")
