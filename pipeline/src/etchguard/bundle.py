"""Immutable run bundles: outputs/<run_id>/ with tables (parquet), JSON and a manifest."""

from __future__ import annotations

import hashlib
import json
import platform
import secrets
import subprocess
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

VERSIONED = ["numpy", "pandas", "pyarrow", "pydantic", "gradio", "plotly"]


def new_run_id(tag: str) -> str:
    return f"{time.strftime('%Y%m%d-%H%M%S')}-{tag}-{secrets.token_hex(2)}"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_sha(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return None


def write_bundle(root: str | Path, run_id: str, *, tables: dict[str, pd.DataFrame],
                 jsons: dict[str, object], meta: dict, files: dict[str, bytes] | None = None
                 ) -> Path:
    """Write a new bundle. Refuses to overwrite an existing run (bundles are immutable)."""
    root = Path(root)
    final = root / run_id
    if final.exists():
        raise FileExistsError(f"bundle {final} already exists (bundles are immutable)")
    tmp = root / f".tmp-{run_id}"
    tmp.mkdir(parents=True)
    for name, df in tables.items():
        df.to_parquet(tmp / f"{name}.parquet", index=False)
    for name, obj in jsons.items():
        (tmp / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))
    for name, blob in (files or {}).items():
        (tmp / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp / name).write_bytes(blob)
    versions = {}
    for pkg in VERSIONED:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    manifest = {
        "run_id": run_id,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "versions": versions,
        "git_sha": _git_sha(Path(__file__).resolve().parents[2]),
        **meta,
        "files": {str(p.relative_to(tmp)): _sha256(p) for p in sorted(tmp.rglob("*"))
                  if p.is_file()},
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    tmp.rename(final)  # atomic publish
    return final


def list_bundles(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "manifest.json").exists()), reverse=True)


def read_json(bundle: str | Path, name: str):
    return json.loads((Path(bundle) / f"{name}.json").read_text())


def read_table(bundle: str | Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(Path(bundle) / f"{name}.parquet")
