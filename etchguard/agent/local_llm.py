"""Small open model on CPU through llama-cpp-python (optional dependency group `agent-local`).

No server process and no network: the GGUF file is loaded from disk on first use. If the package or
the file is missing, available() is False and the assistant uses its deterministic templates.
Settings come from config/agent.yaml; ETCHGUARD_AGENT_THREADS and ETCHGUARD_AGENT_MODEL override.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config/agent_local.yaml"  # config/agent.yaml belongs to the legacy chat agent


def load_config(path: Path | None = None) -> dict:
    p = Path(path or os.environ.get("ETCHGUARD_AGENT_CONFIG") or CONFIG)
    cfg = yaml.safe_load(p.read_text()) if p.exists() else {}
    cfg.setdefault("model_path", "models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
    cfg.setdefault("default_mode", "deterministic")
    cfg.setdefault("n_ctx", 4096)
    cfg.setdefault("n_threads", 2)
    cfg.setdefault("temperature", 0.1)
    cfg.setdefault("max_tokens_answer", 220)
    cfg.setdefault("max_tokens_route", 80)
    if os.environ.get("ETCHGUARD_AGENT_THREADS"):
        cfg["n_threads"] = int(os.environ["ETCHGUARD_AGENT_THREADS"])
    if os.environ.get("ETCHGUARD_AGENT_MODEL"):
        cfg["model_path"] = os.environ["ETCHGUARD_AGENT_MODEL"]
    mp = Path(cfg["model_path"])
    # relative model paths: from the repo root for config/agent.yaml, else from the config's folder
    cfg["model_path"] = str(mp if mp.is_absolute() else (ROOT if p == CONFIG else p.parent) / mp)
    return cfg


class LocalLLM:
    """Lazy wrapper: nothing is imported or loaded until the first call."""

    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self._llm = None
        self._lock = threading.Lock()
        self.error: str | None = None

    @property
    def name(self) -> str:
        return Path(self.cfg["model_path"]).stem

    def available(self) -> bool:
        if self._llm is not None:
            return True
        if self.error:
            return False
        if not Path(self.cfg["model_path"]).exists():
            self.error = f"model file not found: {self.cfg['model_path']}"
            return False
        try:
            import llama_cpp  # noqa: F401
        except ImportError as e:
            self.error = f"llama-cpp-python not installed ({e})"
            return False
        return True

    def load(self):
        with self._lock:
            if self._llm is None:
                if not self.available():
                    raise RuntimeError(self.error)
                from llama_cpp import Llama
                try:
                    self._llm = Llama(model_path=self.cfg["model_path"], n_ctx=self.cfg["n_ctx"],
                                      n_threads=self.cfg["n_threads"], verbose=False,
                                      seed=0)
                except Exception as e:  # noqa: BLE001
                    self.error = f"model failed to load: {e}"
                    raise RuntimeError(self.error) from e
        return self._llm

    def chat(self, messages: list[dict], max_tokens: int, schema: dict | None = None,
             stream: bool = False):
        llm = self.load()
        kw = {"messages": messages, "max_tokens": max_tokens,
              "temperature": self.cfg["temperature"], "top_p": 0.9, "seed": 0}
        if schema is not None:
            kw["response_format"] = {"type": "json_object", "schema": schema}
        if not stream:
            r = llm.create_chat_completion(**kw)
            return r["choices"][0]["message"]["content"] or ""

        def gen():
            for ch in llm.create_chat_completion(stream=True, **kw):
                piece = ch["choices"][0]["delta"].get("content")
                if piece:
                    yield piece
        return gen()
