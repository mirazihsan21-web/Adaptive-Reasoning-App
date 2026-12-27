"""Checks the Modal bill every 15 minutes and stops the apps before the free credit runs out.

After a stop, deploy modal_backend.py and modal_web.py again in the next month.
"""

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent
APPS = ("adaptive-reasoning-demo", "qwen-multi-reasoning")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("modal==1.5.4")
    .add_local_file(str(ROOT / "budget.py"), "/root/budget.py")
)
app = modal.App("budget-guard")


@app.function(
    image=image,
    schedule=modal.Period(minutes=15),
    max_containers=1,
    scaledown_window=2,
    timeout=120,
    retries=2,
)
def check(limit: float | None = None, apps: tuple[str, ...] = APPS) -> str:
    from budget import STOP_APPS_AT, credit_used

    used = credit_used()
    if used < (STOP_APPS_AT if limit is None else limit):
        result = f"${used:.2f} used, apps left running"
    else:
        done = [subprocess.run(["modal", "app", "stop", "--yes", name], capture_output=True, text=True) for name in apps]
        result = f"${used:.2f} used, stopping: " + ", ".join(
            f"{name} ({'stopped' if d.returncode == 0 else d.stderr.strip()[-200:]})" for name, d in zip(apps, done)
        )
    print(result)
    return result
