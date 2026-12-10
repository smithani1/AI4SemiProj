"""Hugging Face Space entry point: the EtchGuard app in PUBLIC mode only (synthetic replay,
summary numbers from final_results.json; no PHM traces, per-bin PHM scores or fault times).
The Ask tab answers from built-in templates over the results file. No API key, no external service."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Forced, not defaults: this bundle must never read anything outside its own assets/ folder.
os.environ["ETCHGUARD_PUBLIC"] = "1"
os.environ["ETCHGUARD_RESULTS"] = str(HERE / "assets" / "final_results.json")
os.environ["ETCHGUARD_ASSETS"] = str(HERE / "assets")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(HERE))
os.environ["ETCHGUARD_AGENT_CONFIG"] = str(HERE / "agent.yaml")
os.environ.setdefault("ETCHGUARD_AGENT_THREADS", "2")


from etchguard_app import app as eg  # noqa: E402

demo = eg.build()

if __name__ == "__main__":
    demo.launch(theme=eg.THEME, css=eg.CSS,
                server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"))
