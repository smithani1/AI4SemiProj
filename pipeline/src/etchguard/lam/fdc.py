"""Wafer-level fault detection on LAM 9600: features, split, detectors, threshold rule.

Everything is fit on train normal wafers only. Thresholds come from validation normal wafers
(rule: false-alarm rate <= max_far). Test wafers (held-out normals plus all faulty wafers)
are scored once by scripts/run_lam9600.py.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

STATS = ("mean", "std", "min", "max", "slope")


# ---------------------------------------------------------------- features
def series_stats(x: np.ndarray) -> dict[str, float]:
    """mean, std (ddof=0), min, max and least-squares slope per sample index."""
    x = np.asarray(x, dtype=float)
    t = np.arange(len(x), dtype=float)
    slope = float(np.polyfit(t, x, 1)[0]) if len(x) >= 2 else 0.0
    return {"mean": float(x.mean()), "std": float(x.std()), "min": float(x.min()),
            "max": float(x.max()), "slope": slope}


def wafer_features(data: np.ndarray, variables: list[str], use: list[str]) -> dict[str, float]:
    """Per-variable summary statistics over the whole wafer record. Keys 'Var|stat'."""
    col = {v: i for i, v in enumerate(variables)}
    out = {}
    for v in use:
        for s, val in series_stats(data[:, col[v]]).items():
            out[f"{v}|{s}"] = val
    return out


def feature_table(wafers: list[dict], variables: list[str], use: list[str]) -> pd.DataFrame:
    rows = []
    for w in wafers:
        meta = {k: w[k] for k in ("wafer_id", "experiment", "wafer_no", "label", "fault_name")}
        rows.append({**meta, "n_samples": int(w["data"].shape[0]),
                     **wafer_features(w["data"], variables, use)})
    return pd.DataFrame(rows)


def feature_names(use: list[str]) -> list[str]:
    return [f"{v}|{s}" for v in use for s in STATS]


# ---------------------------------------------------------------- split
def assign_split(meta: pd.DataFrame, fractions: dict[str, float]) -> pd.Series:
    """Normal wafers: per experiment, in wafer-number (time) order, first train, then
    validation, then test. Faulty wafers: test. No shuffling."""
    split = pd.Series("test", index=meta.index, dtype=object)
    for _, g in meta[meta["label"] == "normal"].groupby("experiment"):
        idx = g.sort_values("wafer_no").index
        n = len(idx)
        n_tr = int(round(fractions["train"] * n))
        n_va = int(round(fractions["validation"] * n))
        split.loc[idx[:n_tr]] = "train"
        split.loc[idx[n_tr:n_tr + n_va]] = "validation"
    return split


# ---------------------------------------------------------------- scaling
class ExperimentScaler:
    """Subtract the train-normal mean of the wafer's own experiment, then divide by the
    pooled std of the centered train features. The experiment number is known for every
    wafer at run time (it is in the wafer name), like a recipe context."""

    def fit(self, X: np.ndarray, exp: np.ndarray):
        self.means = {e: X[exp == e].mean(axis=0) for e in np.unique(exp)}
        C = self._center(X, exp)
        sd = C.std(axis=0)
        self.keep = sd > 1e-12
        self.sd = np.where(self.keep, sd, 1.0)
        return self

    def _center(self, X, exp):
        return X - np.stack([self.means[e] for e in exp])

    def transform(self, X: np.ndarray, exp: np.ndarray) -> np.ndarray:
        return (self._center(X, exp) / self.sd)[:, self.keep]


# ---------------------------------------------------------------- detectors
class M0Limits:
    """Per-feature limits: score = largest |z| over features (z from train normals)."""

    def fit(self, Z):
        return self

    def score(self, Z):
        return np.abs(Z).max(axis=1)


class PCAMonitor:
    """PCA on standardized features keeping `variance` of train variance. T2 and SPE, each
    divided by its train-normal mean; score = the larger of the two ratios."""

    def __init__(self, variance: float = 0.9):
        self.variance = variance

    def fit(self, Z):
        from sklearn.decomposition import PCA

        self.pca = PCA(n_components=self.variance, svd_solver="full").fit(Z)
        self.n_components = int(self.pca.n_components_)
        t2, spe = self.parts(Z)
        self.t2_ref, self.spe_ref = float(t2.mean()), float(spe.mean())
        return self

    def parts(self, Z):
        T = self.pca.transform(Z)
        t2 = (T ** 2 / self.pca.explained_variance_).sum(axis=1)
        R = Z - self.pca.inverse_transform(T)
        spe = (R ** 2).sum(axis=1)
        return t2, spe

    def score(self, Z):
        t2, spe = self.parts(Z)
        return np.maximum(t2 / self.t2_ref, spe / self.spe_ref)


class DenseAE:
    """Small dense autoencoder on standardized features (CPU, fixed seed, full batch).
    Score = mean squared reconstruction error per wafer."""

    def __init__(self, hidden=(16, 4), epochs=2000, lr=1e-3, weight_decay=1e-4, seed=0):
        self.hidden, self.epochs, self.lr, self.wd, self.seed = (
            tuple(hidden), epochs, lr, weight_decay, seed)

    def fit(self, Z):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        d = Z.shape[1]
        h1, h2 = self.hidden
        self.net = nn.Sequential(nn.Linear(d, h1), nn.Tanh(), nn.Linear(h1, h2), nn.Tanh(),
                                 nn.Linear(h2, h1), nn.Tanh(), nn.Linear(h1, d))
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        x = torch.tensor(Z, dtype=torch.float32)
        self.losses = []
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = ((self.net(x) - x) ** 2).mean()
            loss.backward()
            opt.step()
            self.losses.append(loss.item())
        return self

    def score(self, Z):
        import torch

        with torch.no_grad():
            x = torch.tensor(Z, dtype=torch.float32)
            return ((self.net(x) - x) ** 2).mean(dim=1).numpy().astype(float)


# ---------------------------------------------------------------- threshold and stats
def threshold_at_far(val_scores, max_far: float = 0.05) -> float:
    """Smallest threshold among the validation scores such that the share of validation
    normal wafers with score > threshold is <= max_far. Alarm rule: score > threshold."""
    s = np.sort(np.asarray(val_scores, dtype=float))[::-1]
    k = int(math.floor(max_far * len(s)))
    return float(s[min(k, len(s) - 1)])


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> list[float]:
    from scipy.stats import beta

    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]
