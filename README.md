# EtchGuard

**Label-free fault detection and early warning for plasma etch tools.**
Course project, ECE 8803-AI4 (AI for Semiconductors), Georgia Tech, Fall 2026.

📹 **Demo video:** [`EtchGuard_demo.mp4`](EtchGuard_demo.mp4)

---

## What it is

Etch tools log dozens of sensor channels for every wafer. Faults are rare and labels are scarce, so
EtchGuard asks: *can detectors trained only on normal operation flag faulty wafers, and warn before a
tool shuts down?*

We tested this on three data sources:

| Data | Task | Result |
|---|---|---|
| **LAM 9600** metal etch (public benchmark) | Flag faulty wafers from per-wafer sensor traces | PCA (E) and autoencoder (AE) catch **17/21 faulty wafers, with 2/22 normal wafers flagged**. Univariate limits (M0): 14/21, with 1/22. The detectors **do not carry over** to a held-out experiment without re-centering. |
| **Synthetic** etch traces (seeded generator, planted faults) | Early warning before faults | Selected detector E caught **168/226 faults that had a warning sign (74%)** and **0/48 sudden faults**. |
| **PHM 2018 Data Challenge** (ion-mill etch, FlowCool shutdowns) | Early warning before shutdowns | Locked detector C warned in time for **2/43 test shutdowns (4.7%, 95% CI 0.6–15.8%)**. Random alert timing gives 6.2%, so this is **chance level**. |

**Takeaway:** label-free detectors work where faults leave a trace in the sensors (LAM, synthetic).
Early warning on PHM 2018 is no better than chance.

### How the evaluation stays honest
- Episodes are split per tool into train / validation / test, with a purge gap between them.
- Detectors are fit on train and calibrated on validation. One method and one threshold were then
  **locked** (hash-committed) before the test split was opened.
- The test split was evaluated **exactly once**. Anything run after that is labelled *post-hoc*.
- Every detector is compared with a random-timing baseline. None beats it on PHM 2018.

### Detectors
| ID | Method |
|---|---|
| M0 | Per-sensor control limits (baseline) |
| B | Robust z-score |
| C | Physics-informed residual (FlowCool pressure and flow) |
| E | PCA (Hotelling T² + SPE) |
| AE | Dense autoencoder reconstruction error |
| TL | Transfer from other tools |
| I | Supervised classifier (reference) |
| kNN | Fault-detection k-nearest neighbours (exploratory, added later) |

---

## What's in this repo

A bare-bones look at the project: the demo app and the core training code. It has no raw data
and no full experiment harness.

```
app.py, etchguard_app/  demo app (Gradio): Overview, LAM wafers, PHM replay, Compare, Ask
etchguard/agent/        "Ask" assistant: question router, answer templates, number checker
assets/                 final_results.json (all headline numbers) + synthetic replay data
pipeline/               core training code (see below)
EtchGuard_demo.mp4      demo video
```

### `pipeline/`: how the detectors are trained

```
train_lam.py            LAM 9600: fit M0 / E (PCA) / AE on normal wafers, score the faulty ones
train_synthetic.py      streaming early warning on synthetic etch-tool data (PHM 2018 setup, small)
config/                 default.yaml (protocol constants), smoke.yaml, lam9600.yaml
src/etchguard/
  lam/fdc.py            wafer features, per-experiment centering, M0 / PCA T²+SPE / dense AE
  features.py           sensor stream -> fixed time bins, per operating context
  events.py, split.py   fault episodes; per-tool time split with purge gaps
  models/               streaming detectors: limit (M0), robust_z (B), pca (E), physics (C), autoencoder (AE)
  alerts.py             persistence rule that turns scores into alerts
  evaluate.py           alert/event matching, lead time, recall, false-alarm burden
```

```bash
cd pipeline
pip install -r requirements.txt
python train_synthetic.py   # ~1 min on CPU; makes its own data
python train_lam.py         # needs MACHINE_Data.mat from eigenvector.com/data/Etch in data/lam9600/raw/
```

`train_lam.py` reproduces the LAM headline numbers:

```
M0  faulty caught 14/21   normals flagged 1/22
E   faulty caught 17/21   normals flagged 2/22
AE  faulty caught 17/21   normals flagged 2/22
```

The PHM 2018 runs use the same detector code on the real sensor stream. The PHM data is public
(PHM Society 2018 Data Challenge), but at about 30 GB it is not included here.

---

## Run the demo

Requires Python 3.12.

```bash
pip install -r requirements.txt
python app.py
# open http://127.0.0.1:7860
```

### Tabs
- **Overview**: the headline results and the takeaway.
- **LAM wafers**: wafer-level detection results on LAM 9600 for each detector.
- **PHM replay**: step through a synthetic tool run and watch alerts fire before planted faults.
- **Compare**: detectors side by side (catches, false alarms, lead time).
- **Ask**: ask questions in plain English ("How did E do on LAM?", "What is detector C?"). The
  answers come from deterministic templates over `final_results.json` and cite the field they used.
  No API key or external service is involved.

  It scored 1.00 on all three of our question sets. We also tried a local Qwen2.5-0.5B model, which
  scored 0.87 to 1.00 at about 5 s per answer. This build leaves it out (`llama-cpp-python` is not
  in `requirements.txt`). If the model is unavailable, the tab falls back to the templates.

---

## Limitations
- PHM 2018 early warning is at chance. The locked result: 2/43 shutdowns warned, about 6 false
  alarms per tool-day.
- LAM 9600 detectors need re-centering per experiment. Without it, E flags 106/107 normal wafers
  in a held-out experiment.
- The LAM second pass with B and kNN (17/21 and 21/21) ran *after* the first result was seen. It is
  reported as post-hoc, not as a headline.
- Costs are in "false-alarm check" units, not dollars.

## Data sources
- PHM Society 2018 Data Challenge: ion mill etch tool fault data.
- LAM 9600 metal etch data: B. M. Wise, N. B. Gallagher, S. W. Butler, D. D. White, G. G. Barna (1999).
