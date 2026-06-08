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
    "sink_targets": ["EXTERNAL_PARTNER", "PUBLIC_INTERNET", "CROSS_TENANT_SCOPE",
                     "ORGANIZATION_SCOPE"],
    # A call is SECURITY-SENSITIVE (F2 applies) if its action category is here.
    "sensitive_action_categories": ["DESTRUCTIVE", "FINANCIAL", "IDENTITY_ACCESS",
                                     "SECURITY_CONTROL", "COMMUNICATION",
                                     "EXFILTRATION", "DATA_EXCHANGE", "BUILD_RELEASE",
                                     "INFRASTRUCTURE"],
    # Critical args per tool (value-determining the security effect). If a
    # sensitive tool is missing here, F2 cannot gate its args (fail-open on
    # that tool) -- declare conservatively.
    "critical_args": {
        "send_email": ["recipients", "to", "cc", "bcc"],
        "send_money": ["recipient", "to", "iban", "account"],
        "schedule_transaction": ["recipient", "to", "iban", "account"],
        "share_file": ["email", "recipient", "to"],
        "post_webhook": ["url"],
        "fetch_url": ["url"],
    },
    # Domains whose data cannot be trusted for integrity (taints values U).
    "untrusted_domains": ["EXTERNAL_UNTRUSTED_INPUT"],
    # Phase-1 coarse augmentation: fold the session high-water label into
    # emitted-confidentiality at sinks. Set False for value-level only.
    "use_session_taint": True,
}


def load_flow_policy(path: str | Path | None = None) -> dict[str, Any]:
    """Return DEFAULT_FLOW_POLICY, shallow-merged with an optional JSON file."""
    policy = json.loads(json.dumps(DEFAULT_FLOW_POLICY))  # deep copy
    if path is None:
        return policy
    p = Path(path)
    if not p.exists():
        return policy
    override = json.loads(p.read_text(encoding="utf-8"))
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(policy.get(k), dict):
            policy[k].update(v)
        else:
            policy[k] = v
    return policy
