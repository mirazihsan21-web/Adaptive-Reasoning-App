"""Checks the Modal bill after each answer. At $27 it stops this app, at $29 everything on the account.

After a stop, deploy modal_backend.py and modal_web.py again in the next month.
"""

import json
import subprocess
from datetime import datetime, timezone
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


def running_apps() -> list[str]:
    """IDs of every app on the account that is not stopped, except this guard."""
    listed = subprocess.run(["modal", "app", "list", "--json"], capture_output=True, text=True, check=True)
    apps = [{key.lower().replace(" ", "_"): value for key, value in row.items()} for row in json.loads(listed.stdout)]
    return [a["app_id"] for a in apps if a["state"] != "stopped" and a["description"] != app.name]


@app.function(
    image=image,
    max_containers=1,
    scaledown_window=2,
    timeout=240,
    retries=2,
)
def check(pretend_used: float | None = None, only: tuple[str, ...] | None = None, dry_run: bool = False) -> str:
    """The arguments are for testing. The model runs this without any, after each answer."""
    from budget import HARD_BREAK_AT, STOP_APPS_AT, credit_used

    if pretend_used is None:
        used = credit_used()
        # The page reads this saved amount, so it does not check the bill itself
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        usage = modal.Dict.from_name("reasoning-demo-usage", create_if_missing=True)
        usage["bill"] = {"month": month, "used": used}
    else:
        used = pretend_used
    if used >= HARD_BREAK_AT:
        targets = running_apps()
    elif used >= STOP_APPS_AT:
        targets = list(APPS)
    else:
        targets = []
    if only is not None:
        targets = [t for t in targets if t in only]

    result = f"${used:.2f} used, " + (f"stopping {len(targets)}" if targets else "nothing to stop")
    for target in targets:
        if dry_run:
            result += f" | would stop {target}"
            continue
        done = subprocess.run(["modal", "app", "stop", "--yes", target], capture_output=True, text=True)
        result += f" | {target}: " + ("stopped" if done.returncode == 0 else done.stderr.strip()[-200:])
    print(result)
    return result
