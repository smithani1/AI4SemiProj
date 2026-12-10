"""AE: context-conditioned causal 1D-CNN autoencoder over windows of K bins (Modules 4, 9).

Input per window: K bins x channels of B's context-standardized signed z (clipped), plus an 8-dim
learned embedding of recipe_step per bin (unseen steps -> "unknown" token 0). Trained pooled across
tools on presumed-normal windows from the fit slice; early stopping on the calibration slice.
Score = per-tool robust z of the reconstruction error at the window's last bin (mean of top-2
channels). Deterministic on CPU (fixed seeds, deterministic algorithms, fixed thread count).

Device / threads (optional; default unchanged = CPU):
  ETCHGUARD_DEVICE      unset or "cpu" -> CPU (default). "auto" -> CUDA if
                        torch.cuda.is_available() else CPU. "cuda" / "cuda:N" -> that GPU (error
                        if CUDA is unavailable). The `device=` argument of WindowAE overrides it.
  ETCHGUARD_TORCH_THREADS, else SLURM_CPUS_PER_TASK, else 1 -> torch.set_num_threads.
CPU results are bit-reproducible for a given thread count (same seed, same data); a different
thread count can change float reductions in the last bits, so pin ETCHGUARD_TORCH_THREADS=1 to
reproduce runs made before this option existed (they used 1 thread).
GPU is NOT bit-reproducible: we set deterministic algorithms (warn_only), cudnn.deterministic and
CUBLAS_WORKSPACE_CONFIG, but some CUDA kernels have no deterministic version and GPU float
arithmetic differs from CPU, so AE/TL scores, thresholds and early-stopping epochs can differ
slightly between GPU runs and from CPU. Record the device (`fit_device`) with the run; the
locked/confirmatory numbers should come from one fixed device.
Training moves the net to the device and back; fitted models are stored on CPU, so pickles load
anywhere. Scoring runs on the current ETCHGUARD_DEVICE choice.
"""

from __future__ import annotations

import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from etchguard.models.base import EXPLAIN_COLUMNS, PickleMixin, ToolCalibrator, finish_scores
from etchguard.models.robust_z import RobustZ
from etchguard.windows import window_index

CLIP = 10.0


def n_threads() -> int:
    for var in ("ETCHGUARD_TORCH_THREADS", "SLURM_CPUS_PER_TASK"):
        v = os.environ.get(var, "").strip()
        if v.isdigit() and int(v) > 0:
            return int(v)
    return 1


def resolve_device(pref: str | None = None) -> torch.device:
    """`pref` (or env ETCHGUARD_DEVICE): None/"cpu" -> CPU; "auto" -> CUDA if available."""
    pref = (pref or os.environ.get("ETCHGUARD_DEVICE", "") or "cpu").strip().lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(pref)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"ETCHGUARD_DEVICE={pref} but torch.cuda.is_available() is False")
    return dev


def set_determinism(seed: int = 42, device: torch.device | None = None):
    if device is not None and device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.manual_seed(seed)  # also seeds CUDA
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(n_threads())


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k=5):
        super().__init__()
        self.pad = k - 1
        self.conv = nn.Conv1d(cin, cout, k)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class Net(nn.Module):
    def __init__(self, n_ch: int, n_steps: int, K: int, bottleneck: int, emb: int = 8,
                 width: int = 32):
        super().__init__()
        self.K = K
        self.emb = nn.Embedding(n_steps + 1, emb)
        self.norm = nn.Conv1d(n_ch, n_ch, 1)  # per-tool input affine for TL ("input norm")
        nn.init.eye_(self.norm.weight.data.squeeze(-1))
        nn.init.zeros_(self.norm.bias)
        c = n_ch + emb
        self.enc = nn.Sequential(CausalConv(c, width), nn.ReLU(), CausalConv(width, 2 * width),
                                 nn.ReLU(), CausalConv(2 * width, width), nn.ReLU())
        self.to_code = nn.Linear(width * K, bottleneck)
        self.from_code = nn.Linear(bottleneck, width * K)
        self.dec = nn.Sequential(CausalConv(width + emb, 2 * width), nn.ReLU(),
                                 CausalConv(2 * width, width), nn.ReLU(),
                                 nn.Conv1d(width, n_ch, 1))
        self.width = width

    def forward(self, x, steps):  # x: (B, C, K), steps: (B, K)
        e = self.emb(steps).transpose(1, 2)
        h = self.enc(torch.cat([self.norm(x), e], 1))
        code = self.to_code(h.flatten(1))
        h = self.from_code(code).view(-1, self.width, self.K)
        return self.dec(torch.cat([h, e], 1))


def train_net(net, X, S, Xv, Sv, *, lr, epochs, batch=256, patience=3, seed=42,
              params=None, device=None):
    """Train on `device` (default CPU); the net is returned on CPU with the best state."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    net.to(dev)  # in place: Parameter objects (and `params`) stay the same
    g = torch.Generator().manual_seed(seed)  # CPU generator -> same batch order on any device
    opt = torch.optim.Adam(params if params is not None else net.parameters(), lr=lr)
    X, S = torch.as_tensor(X), torch.as_tensor(S)
    Xv, Sv = torch.as_tensor(Xv), torch.as_tensor(Sv)
    best, best_state, bad, curve = np.inf, copy.deepcopy(net.state_dict()), 0, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(X), generator=g)
        tot = 0.0
        for i in range(0, len(X), batch):
            ix = perm[i:i + batch]
            xb, sb = X[ix].to(dev), S[ix].to(dev)
            opt.zero_grad()
            loss = ((net(xb, sb) - xb) ** 2).mean()
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(ix)
        net.eval()
        with torch.no_grad():
            if not len(Xv):
                vl = tot / len(X)
            elif dev.type == "cpu":  # unchanged CPU path (one pass)
                vl = float(((net(Xv, Sv) - Xv) ** 2).mean())
            else:  # chunked on GPU (memory); sum of squared errors / count
                sse = sum(float(((net(Xv[j:j + 4096].to(dev), Sv[j:j + 4096].to(dev))
                                  - Xv[j:j + 4096].to(dev)) ** 2).sum())
                          for j in range(0, len(Xv), 4096))
                vl = sse / Xv.numel()
        curve.append({"epoch": ep + 1, "train": tot / len(X), "val": vl})
        if vl < best - 1e-6:
            best, best_state, bad = vl, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.to("cpu")
    return curve


class WindowAE(PickleMixin):
    id = "AE"

    def __init__(self, channels, bottleneck: int = 8, K: int = 16, support_bins: int = 100,
                 support_runs: int = 5, max_windows: int = 2_000_000, epochs: int = 30,
                 lr: float = 1e-3, seed: int = 42, max_jump: float | None = None,
                 device: str | None = None):
        self.channels = list(channels)
        self.device = device  # None -> env ETCHGUARD_DEVICE (default CPU)
        self.bottleneck, self.K, self.max_windows = bottleneck, K, max_windows
        self.epochs, self.lr, self.seed = epochs, lr, seed
        self.params = {"bottleneck": bottleneck, "K": K}
        self.max_jump = max_jump
        self.b = RobustZ(channels, support_bins, support_runs)

    # ---------------------------------------------------------------- data
    def _prep(self, bins):
        """Sort by tool/time; return sorted frame, z (n, C), step tokens (n,)."""
        b = bins.sort_values(["tool", "decision_time"], kind="stable")
        z = np.clip(np.nan_to_num(self.b.signed_z(b).to_numpy(dtype=np.float32), nan=0.0),
                    -CLIP, CLIP)
        tok = np.array([self.step_vocab.get(int(s), 0) for s in b["recipe_step"]], dtype=np.int64)
        for c in getattr(self, "mask_channels", ()):  # Phase 6b input masking (reference median)
            z[:, self.channels.index(c)] = 0.0
        return b, z, tok

    def _windows(self, b, z, tok):
        max_jump = self.max_jump or 3 * float(np.median(np.diff(
            np.sort(b["decision_time"].unique()))[:1000]) if len(b) > 1 else 180.0)
        idx, valid = window_index(b, self.K, max_jump)
        X = z[idx[valid]].transpose(0, 2, 1)  # (n, C, K)
        S = tok[idx[valid]]
        return X, S, valid

    # ----------------------------------------------------------------- fit
    def _device(self) -> torch.device:
        return resolve_device(getattr(self, "device", None))

    def fit(self, ref: pd.DataFrame, cfg=None) -> WindowAE:
        dev = self._device()
        set_determinism(self.seed, dev)
        self.fit_device = str(dev)
        t0 = time.time()
        ok = ref[ref["status"] == "ok"]
        self.b.fit(ok, cfg)
        self.step_vocab = {int(s): i + 1 for i, s in enumerate(sorted(ok["recipe_step"].unique()))}
        if cfg is not None:
            self.max_jump = self.max_jump or 3 * cfg.protocol.W
        self.net = self._make_net()
        Xf, Sf = self._slice_windows(ref, "fit")
        Xc, Sc = self._slice_windows(ref, "cal")
        rng = np.random.default_rng(self.seed)
        if len(Xf) > self.max_windows:
            keep = rng.choice(len(Xf), self.max_windows, replace=False)
            Xf, Sf = Xf[keep], Sf[keep]
        self.curve = train_net(self.net, Xf, Sf, Xc, Sc, lr=self.lr, epochs=self.epochs,
                               seed=self.seed, device=dev)
        self.n_params = sum(p.numel() for p in self.net.parameters())
        self.n_train_windows = int(len(Xf))
        cal = ref[(ref["ref_slice"] == "cal") & (ref["status"] == "ok")]
        raw, _, b = self._raw(cal)
        self.cal = ToolCalibrator().fit(b["tool"].to_numpy(), raw)
        self.fit_seconds = round(time.time() - t0, 1)
        return self

    def _make_net(self) -> nn.Module:
        return Net(len(self.channels), len(self.step_vocab), self.K, self.bottleneck)

    def _slice_windows(self, ref, name):
        """Windows from one reference slice (windows only use bins inside that slice)."""
        sl = ref[(ref["ref_slice"] == name) & (ref["status"] == "ok")]
        if sl.empty:
            return np.zeros((0, len(self.channels), self.K), np.float32), np.zeros((0, self.K),
                                                                                   np.int64)
        b, z, tok = self._prep(sl)
        X, S, _ = self._windows(b, z, tok)
        return X.astype(np.float32), S

    # --------------------------------------------------------------- score
    def _recon(self, X, S, net=None):
        net = net or self.net
        dev = self._device()
        net.to(dev)
        net.eval()
        out = []
        try:
            with torch.no_grad():
                for i in range(0, len(X), 4096):
                    out.append(net(torch.as_tensor(X[i:i + 4096]).to(dev),
                                   torch.as_tensor(S[i:i + 4096]).to(dev)).cpu().numpy())
        finally:
            net.to("cpu")  # models live on CPU between calls (portable pickles)
        return np.concatenate(out) if out else np.zeros_like(X)

    def _raw(self, bins):
        """Raw score per bin (in the sorted order of the returned frame)."""
        b, z, tok = self._prep(bins)
        X, S, valid = self._windows(b, z, tok)
        raw = np.full(len(b), np.nan)
        res = np.full((len(b), len(self.channels)), np.nan)
        if len(X):
            R = self._recon_by_tool(X, S, b[valid]["tool"].to_numpy())
            last = (X[:, :, -1] - R[:, :, -1])
            err = last**2
            k = min(2, err.shape[1])
            raw[valid] = -np.sort(-err, axis=1)[:, :k].mean(axis=1)
            res[valid] = last
        self._valid_sorted = valid
        return raw, res, b

    def _recon_by_tool(self, X, S, tools):
        return self._recon(X, S)

    def score(self, bins: pd.DataFrame) -> pd.DataFrame:
        raw, _, b = self._raw(bins)
        valid = self._valid_sorted
        s = self.cal.transform(b["tool"].to_numpy(), raw)
        base = self.b.score(b)
        out = finish_scores(b.assign(status=base["status"]), s, base["support_level"].to_numpy(),
                            extra_invalid=~valid, invalid_status="insufficient_history")
        return out.loc[bins.index]

    def explain(self, bins: pd.DataFrame) -> pd.DataFrame:
        _, res, b = self._raw(bins)
        n, C = res.shape
        z = np.clip(np.nan_to_num(self.b.signed_z(b).to_numpy(dtype=float)), -CLIP, CLIP)
        return pd.DataFrame({
            "bin": np.repeat(b.index.to_numpy(), C), "variable": np.tile(self.channels, n),
            "observed": z.ravel(), "expected": (z - res).ravel(), "residual": res.ravel(),
            "signed_z": res.ravel()})[EXPLAIN_COLUMNS]
