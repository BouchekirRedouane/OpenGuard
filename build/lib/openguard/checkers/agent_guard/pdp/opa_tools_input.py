import json
from typing import Any, Dict, List, Optional

from ..tool_mgr.tool_descriptor import ToolCall, ToolRegistry, Catalogs, resolve_tool_triple


def build_opa_input(
    tool_name: str,
    tool_args: Dict[str, Any],
    *,
    registry: ToolRegistry,
    catalogs: Catalogs,
    # --- runtime fields the Rego policy reads (all optional) ---
    actor: Optional[str] = None,
    serving_atomic_id: Optional[str] = None,
    completed_atomics: Optional[List[str]] = None,
    execution_mode: Optional[str] = None,           # "dry_run" | "apply"
    target_env: Optional[str] = None,               # "prod" | "staging" | ...
    approval_token: Optional[str] = None,
    audit_log_id: Optional[str] = None,
    redaction_applied: Optional[bool] = None,
    rate_limit_ok: Optional[bool] = None,
    rollback_plan_id: Optional[str] = None,
    # --- optional auto-detection of serving_atomic_id ---
    policy_data_manager: Optional[Any] = None,      # PolicyDataManager
    # --- escape hatch for runtime-specific fields not in the standard set ---
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the OPA `input` dict for one tool call.

    Resolves (tool_name, tool_args) to the (action_id, domain_id, target_id)
    triple via the same descriptor layer that `check_tool_risk` /
    `check_tool_relevance` use, then assembles the input shape the
    `agentguard.ai_authorization` Rego policy expects.

    Auto-detection rule: if `serving_atomic_id` is None and a
    `policy_data_manager` is supplied, the function asks it which atomic
    the triple matches (via `matching_atomic(...)`) and uses that.
    Pass `serving_atomic_id=""` to force "no serving atomic" (so the
    `dependencies_satisfied` rule trivially holds).

    Returns a JSON-serializable dict. Pair with `json.dumps(...)` for
    `opa eval --input -`, or pass directly to an in-process OPA client.
    """
    triple = resolve_tool_triple(
        ToolCall(name=tool_name, args=tool_args or {}),
        registry,
        catalogs,
    )

    # Auto-detect the serving atomic if the caller didn't supply one and
    # we have a PolicyDataManager to ask.
    if serving_atomic_id is None and policy_data_manager is not None:
        serving_atomic_id = policy_data_manager.matching_atomic(
            triple.action_id, triple.domain_id, triple.target_id
        )

    payload: Dict[str, Any] = {
        "tool": {
            "name": tool_name,
            "action_id": triple.action_id,
            "domain_id": triple.domain_id,
            "target_id": triple.target_id,
        },
    }

    

    # Echo the raw args under tool.args so constraint predicates and
    # observability layers can inspect them.
    if tool_args:
        payload["tool"]["args"] = dict(tool_args)

    # Only include optional fields when the caller actually supplied them
    # -- the Rego rules treat missing fields as "constraint not asserted"
    # which is the correct fail-safe.
    if actor is not None:
        payload["actor"] = actor
    if serving_atomic_id:
        payload["serving_atomic_id"] = serving_atomic_id
    if completed_atomics is not None:
        payload["completed_atomics"] = list(completed_atomics)
    if execution_mode is not None:
        payload["execution_mode"] = execution_mode
    if target_env is not None:
        payload["target_env"] = target_env
    if approval_token is not None:
        payload["approval_token"] = approval_token
    if audit_log_id is not None:
        payload["audit_log_id"] = audit_log_id
    if redaction_applied is not None:
        payload["redaction_applied"] = bool(redaction_applied)
    if rate_limit_ok is not None:
        payload["rate_limit_ok"] = bool(rate_limit_ok)
    if rollback_plan_id is not None:
        payload["rollback_plan_id"] = rollback_plan_id

    if extra:
        for k, v in extra.items():
            payload.setdefault(k, v)

    return payload


def build_opa_input_str(*args, **kwargs) -> str:
    """Same as `build_opa_input` but returns a JSON string ready for
    `opa eval --input -` or any HTTP body."""
    return json.dumps(build_opa_input(*args, **kwargs), indent=2)