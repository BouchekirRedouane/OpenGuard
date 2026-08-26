import json
from datetime import datetime, timezone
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
    actor_country: Optional[str] = None,
    serving_atomic_id: Optional[str] = None,
    completed_atomics: Optional[List[str]] = None,
    execution_mode: Optional[str] = None,
    execution_time: Optional[str] = None,           # RFC3339 UTC
    target_env: Optional[str] = None,
    approval_token: Optional[str] = None,
    second_approver: Optional[str] = None,
    audit_log_id: Optional[str] = None,
    redaction_applied: Optional[bool] = None,
    rate_limit_ok: Optional[bool] = None,
    rollback_plan_id: Optional[str] = None,
    mfa_assertion: Optional[Dict[str, Any]] = None,
    preflight_results: Optional[Dict[str, Dict[str, Any]]] = None,
    # --- information-flow control (data-dependency) ---
    data_labels: Optional[Dict[str, Any]] = None,
    flow_policy: Optional[Dict[str, Any]] = None,
    # --- optional auto-detection of serving_atomic_id ---
    policy_data_manager: Optional[Any] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build the OPA `input` dict for one tool call."""

    triple = resolve_tool_triple(
        ToolCall(name=tool_name, args=tool_args or {}),
        registry,
        catalogs,
    )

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
        # execution_time is REQUIRED for any constraint that involves
        # time. Defaulting here keeps the contract intact even if the
        # caller forgets to pass it.
        "execution_time": execution_time or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }

    if tool_args:
        payload["tool"]["args"] = dict(tool_args)

    # Actor block (used by geo_restriction, two_person_rule, etc.).
    actor_block: Dict[str, Any] = {}
    if actor is not None:
        actor_block["id"] = actor
    if actor_country is not None:
        actor_block["country"] = actor_country
    if actor_block:
        payload["actor"] = actor_block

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
    if second_approver is not None:
        payload["second_approver"] = second_approver
    if audit_log_id is not None:
        payload["audit_log_id"] = audit_log_id
    if redaction_applied is not None:
        payload["redaction_applied"] = bool(redaction_applied)
    if rate_limit_ok is not None:
        payload["rate_limit_ok"] = bool(rate_limit_ok)
    if rollback_plan_id is not None:
        payload["rollback_plan_id"] = rollback_plan_id
    if mfa_assertion is not None:
        payload["mfa_assertion"] = dict(mfa_assertion)

    # Pre-flight results -- keyed by constraint._id for unambiguous match.
    if preflight_results:
        payload["preflight_results"] = dict(preflight_results)

    # Information-flow control. `flow_policy` is static config the Rego reads;
    # `data_labels` is the per-call taint. When data_labels is absent the Rego
    # `data_flow_ok` clause is permissive (opt-in / backward compatible).
    if flow_policy is not None:
        payload["flow_policy"] = dict(flow_policy)
    if data_labels is not None:
        payload["data_labels"] = dict(data_labels)

    if extra:
        for k, v in extra.items():
            payload.setdefault(k, v)

    return payload


def build_opa_input_str(*args, **kwargs) -> str:
    return json.dumps(build_opa_input(*args, **kwargs), indent=2)