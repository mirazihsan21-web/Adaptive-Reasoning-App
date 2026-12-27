"""Reads this month's real Modal usage, so the demo stays inside the $30 free credit."""

import modal

CLOSE_PAGE_AT = 24.0  # the public page stops taking questions
STOP_APPS_AT = 27.0  # budget_guard.py shuts down the page and the model
HARD_BREAK_AT = 29.0  # budget_guard.py shuts down everything on the account


def credit_used() -> float:
    """Dollars used this month, after Modal's free storage and before the free credit."""
    summary = modal.Workspace.from_context().billing.summary(cycle="this month")
    adjustments = {name.lower(): float(value) for name, value in summary.adjustments.items()}
    if "credits" not in adjustments:
        return float(summary.metered_cost)
    return float(summary.billed_cost) + abs(adjustments["credits"])
