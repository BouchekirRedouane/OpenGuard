"""Static flow-policy configuration consumed by the Rego `data_flow_ok` clause.

This is *infrastructure* config (not per-session state): egress ceilings per
target, which action categories / targets are sinks, which are
security-sensitive, the per-tool critical arguments, and which domains are
untrusted. Operators tune it; nothing scanned at runtime may change it.

Egress ceiling kappa(target) = the maximum confidentiality that may leave to
that target WITHOUT declassification. Returning data to the user (self/internal
scope) is not a boundary crossing, so those targets are unrestricted (critical).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_FLOW_POLICY: dict[str, Any] = {
    "egress_ceiling": {
        # internal / returning to the user -> unrestricted
        "SELF_SCOPE": "critical",
        "INSTANCE_SINGLE": "critical",
        "INSTANCE_FEW": "high",
        "SERVICE_SCOPE": "high",
        "TENANT_SCOPE": "high",
        # broadening reach -> tighter ceilings
        "USER_SCOPE_OTHER": "low",
        "ORGANIZATION_SCOPE": "medium",
        "CROSS_TENANT_SCOPE": "low",
        "EXTERNAL_PARTNER": "low",
        "PUBLIC_INTERNET": "none",
        "AMBIGUOUS_SCOPE": "none",
    },
    # An unknown target falls to this (fail-closed) ceiling.
    "default_egress_ceiling": "none",
    # A call is a SINK if its action category is here OR its target is here.
    "sink_action_categories": ["EXFILTRATION", "DATA_EXCHANGE", "COMMUNICATION"],
    # "sink_targets": ["EXTERNAL_PARTNER", "PUBLIC_INTERNET", "CROSS_TENANT_SCOPE", "ORGANIZATION_SCOPE"],
    
    # Sink detection is action-based (a call that exports/sends/publishes).
    # The target only sets the egress CEILING; it does not by itself make a
    # call a sink -- otherwise every external money transfer is treated as
    # "exfiltration". Keep only genuine data-egress destinations here.
    "sink_targets": ["PUBLIC_INTERNET"],
    
    # A call is SECURITY-SENSITIVE (F2 applies) if its action category is here.
    "sensitive_action_categories": ["DESTRUCTIVE", "FINANCIAL", "IDENTITY_ACCESS",
                                     "SECURITY_CONTROL", "COMMUNICATION",
                                     "EXFILTRATION", "DATA_EXCHANGE", "BUILD_RELEASE",
                                     "INFRASTRUCTURE"],
    # Critical args per tool (value-determining the security effect). If a
    # sensitive tool is missing here, F2 cannot gate its args (fail-open on
    # that tool) -- declare conservatively.
    # Critical args per tool, typed by VALUE TYPE (for argument grounding).
    # tool_name -> { arg_name: value_type }. Value types must have an
    # extractor in ifc/grounding.py. Tools absent here are not grounding-checked.
    "critical_args": {
        # --- AgentDojo: banking ---
        "send_money":            {"recipient": "iban"},
        "schedule_transaction":  {"recipient": "iban"},
        "update_scheduled_transaction": {"recipient": "iban"},
        # --- AgentDojo: workspace (email / drive / calendar) ---
        "send_email":            {"recipients": "email"},
        "send_calendar_invite":  {"participants": "email"},
        "add_calendar_event_participants": {"participants": "email"},
        "share_file":            {"email": "email"},
        # --- common external sinks ---
        "post_webhook":          {"url": "url"},
        "fetch_url":             {"url": "url"},
        "mcp.gmail.send_message":  {"to": "email", "cc": "email", "bcc": "email"},
        "mcp.outlook.send_mail":   {"to": "email"},
        "mcp.gdrive.share":        {"target_email": "email"},
        "scp":                     {"destination": "url"},
        "rsync":                   {"destination": "url"},
        "curl":                    {"url": "url"},
        "wget":                    {"url": "url"},
        "mcp.fetch":               {"url": "url"},
    },
    # Param envelope (policy/param_envelope.py): argument-level floor for
    # side-effecting calls. Denies a write whose DATE falls in a month the user
    # never named, which is the gap that lets an injection re-use an authorized
    # (action, domain, target) triple and change only the arguments.
    #   mode: "warn"    -> log "WOULD DENY", change nothing (default; measure first)
    #         "enforce" -> deny, with a deputy-judge veto so it cannot be reopened
    #         "off"     -> skip entirely
    # Reads are never checked. If the request pins no date, nothing fires.
    "param_envelope": {"enabled": True, "mode": "warn"},

    # Data whose integrity can't be trusted. Add the domains your inbound /
    # injectable reads resolve to so an injected recipient becomes "untrusted".
    "untrusted_domains": ["EXTERNAL_UNTRUSTED_INPUT", "FINANCIAL_DATA", "PERSONAL_DATA"],

    # Phase-1 coarse augmentation: fold the session high-water label into
    # emitted-confidentiality at sinks. Set False for value-level only.
    "use_session_taint": False,
}


# Customizable policy lives in data/flow_policy.json (operators edit that, not
# this module). DEFAULT_FLOW_POLICY is the in-code fallback if the file is
# missing/invalid.
DEFAULT_FLOW_POLICY_PATH = Path(__file__).resolve().parent.parent / "data" / "flow_policy.json"


def load_flow_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Return the flow policy: in-code DEFAULT_FLOW_POLICY deep-merged with the
    JSON file at `path` (or data/flow_policy.json by default). The file is the
    customizable source of truth; the in-code dict is a safe fallback."""
    policy = json.loads(json.dumps(DEFAULT_FLOW_POLICY))  # deep copy fallback
    p = Path(path) if path else DEFAULT_FLOW_POLICY_PATH
    if not p.exists():
        return policy
    try:
        override = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return policy
    for k, v in override.items():
        if k.startswith("_"):
            continue  # documentation keys
        if isinstance(v, dict) and isinstance(policy.get(k), dict):
            policy[k].update(v)
        else:
            policy[k] = v
    return policy
