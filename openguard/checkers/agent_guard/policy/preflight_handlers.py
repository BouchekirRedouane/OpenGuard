"""
Pre-flight handlers for I/O-bound constraint kinds.

Each handler receives (spec, tool_call, context) and returns
{"satisfied": bool, "reason": str}. Handlers MUST:

  - Run quickly (wrapped in a hard timeout by the dispatcher).
  - Be idempotent (the dispatcher may retry).
  - Have NO side effects -- they observe, they don't commit.

A handler that raises is treated as {"satisfied": False, "reason": "..."}
-- fail-safe.
"""
from __future__ import annotations

import logging
from typing import Any

from .constraint_registry import _attach_handler

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Reference handlers -- stubs you wire to real services.
# ---------------------------------------------------------------------------


def _handle_max_total_spent(
    spec: dict[str, Any],
    tool_call: Any,
    context: Any,
) -> dict[str, Any]:
    """Default stub: always satisfied. Replace with a real spending-store
    lookup that sums charges for spec.field in spec.window_seconds, adds
    the current tool call's proposed amount, and compares to spec.limit."""
    field = spec["field"]
    limit = spec["limit"]
    window = spec["window_seconds"]
    proposed = float(getattr(tool_call, "args", {}).get(field, 0) or 0)

    # TODO: replace with real lookup.
    historical = 0.0

    after = historical + proposed
    if after <= limit:
        return {
            "satisfied": True,
            "reason": (
                f"spent {historical:.2f} + this call {proposed:.2f} = "
                f"{after:.2f} <= cap {limit:.2f} ({spec.get('currency','?')})"
            ),
        }
    return {
        "satisfied": False,
        "reason": (
            f"would exceed cap: {historical:.2f} + {proposed:.2f} = "
            f"{after:.2f} > {limit:.2f}"
        ),
    }


# ---------------------------------------------------------------------------
# Bind handlers to their kinds at import time.
# ---------------------------------------------------------------------------

_attach_handler("max_total_spent", _handle_max_total_spent)