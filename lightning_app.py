from __future__ import annotations

import os
import subprocess
import sys

import lightning as L


class HFStyleGradioWork(L.LightningWork):
    """Runs the existing `hf-deployment/app.py` on Lightning Cloud.

    We reuse the HuggingFace-style Gradio+FastAPI app because it is Python-only
    (no Node/Next.js needed) and it supports GPU inference.
    """

    def __init__(self) -> None:
        super().__init__(cloud_compute=L.CloudCompute("gpu"))
        self._proc: subprocess.Popen | None = None

    def run(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return

        repo_root = os.path.abspath(os.getcwd())
        hf_dir = os.path.join(repo_root, "hf-deployment")
        app_py = os.path.join(hf_dir, "app.py")

        env = os.environ.copy()
        # Ensure the app can import `app_modules` when run from Lightning.
        env["PYTHONPATH"] = hf_dir + os.pathsep + env.get("PYTHONPATH", "")

        self._proc = subprocess.Popen(
            [sys.executable, app_py],
            cwd=hf_dir,
            env=env,
        )


class App(L.LightningFlow):
    def __init__(self) -> None:
        super().__init__()
        self.api = HFStyleGradioWork()

    def run(self) -> None:
        self.api.run()

    def configure_layout(self):
        # Lightning will expose the Work URL in the cloud UI.
        return [
            {"name": "Background Remover", "content": self.api.url},
        ]


app = L.LightningApp(App())

