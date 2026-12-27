"""Hosts the public demo page (demo.py) on Modal. Deploy modal_backend.py first."""

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
FILES = ("demo.py", "answer_units.py", "name_check.py", "budget.py", "frontend.py", "api_security.py")

image = modal.Image.debian_slim(python_version="3.11").uv_pip_install(
    "streamlit>=1.41,<2", "requests>=2.32,<3", "modal==1.5.4"
)
for name in FILES:
    image = image.add_local_file(str(ROOT / name), f"/app/{name}")
image = image.add_local_file(str(ROOT / ".streamlit/config.toml"), "/app/.streamlit/config.toml")

app = modal.App("adaptive-reasoning-demo")


@app.function(image=image, min_containers=0, max_containers=2, scaledown_window=300, timeout=3600)
@modal.concurrent(max_inputs=50)
@modal.web_server(8501, startup_timeout=60)
def web():
    subprocess.Popen(
        "streamlit run demo.py --server.port 8501 --server.address 0.0.0.0 --server.headless true",
        shell=True,
        cwd="/app",
    )
