"""Streaming early-warning pipeline on synthetic etch-tool data (the PHM 2018 setup, small).

    python train_synthetic.py

Generates a seeded synthetic fleet with planted faults -> bins the sensor stream -> builds fault
episodes -> splits each tool by time -> fits detector B (robust z per operating context) on
train-normal bins -> raises persistent alerts on validation -> scores lead time and recall.
Writes a run bundle to outputs/.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from etchguard.config import load_config  # noqa: E402
from etchguard.pipeline import run_smoke  # noqa: E402

out = run_smoke(load_config(HERE / "config" / "smoke.yaml"))
m = json.loads((out / "metrics.json").read_text())["B"]
print("run bundle:", out)
print(json.dumps({k: m[k] for k in m if not isinstance(m[k], (dict, list))}, indent=1))
