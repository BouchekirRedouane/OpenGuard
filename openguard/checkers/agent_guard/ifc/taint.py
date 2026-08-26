"""ArgTaint: turn a tool call + the label store into the `data_labels` block
the Rego `data_flow_ok` clause consumes.

  data_labels = {
      "emit_conf":  "<level>",     # max confidentiality of values this call carries
      "emit_trust": "trusted|untrusted",
      "arg_trust":  {"<critical_arg>": "trusted|untrusted", ...}
  }

`emit_*` drives F1 (confidentiality / no-exfil); `arg_trust` drives F2
(integrity / no untrusted -> sensitive arg).
"""
from __future__ import annotations

from typing import Any

from .labels import BOTTOM, DataLabel, Trust
from .label_store import LabelStore, MIN_MATCH


# Arg names that ADDRESS a resource (where an action goes / where a read comes
# from) rather than carry payload. Override per deployment via the optional
# `address_args` key in flow_policy.json.
_ADDRESS_ARG_NAMES = {
    "url", "link", "href", "uri", "page", "address",
    "recipient", "recipients", "channel", "to", "cc", "bcc",
    "file_path", "path", "event_id", "user", "user_email",
}


def _arg_values(tool_args: dict[str, Any]) -> list[Any]:
    vals: list[Any] = []
    for v in (tool_args or {}).values():
        if isinstance(v, (list, tuple)):
            vals.extend(v)
        else:
            vals.append(v)
    return vals


def compute_data_labels(
    tool_name: str,
    tool_args: dict[str, Any],
    store: LabelStore,
    flow_policy: dict[str, Any],
    signed_request: str = "",
) -> dict[str, Any]:
    """Value-level taint (Phase 2) + optional session high-water (Phase 1)."""
    # --- emitted confidentiality/trust: join over the PAYLOAD arg values ------
    # Destination/addressing args (recipient, channel, to, url, ...) decide WHERE
    # the action goes -- they set the κ ceiling and are grounded by F2 -- they are
    # NOT the data being carried out. Including them here is a category error: a
    # recipient/handle that merely *appears inside* a labeled read (e.g. an
    # injected message that names "Alice") would otherwise inflate the
    # confidentiality of the CONTENT and block a benign send. We therefore exclude
    # the F2 critical args and any explicit `emit_exclude_args` from emit_conf.
    excluded = set(flow_policy.get("critical_args", {}).get(tool_name, {}).keys())
    excluded |= set(flow_policy.get("emit_exclude_args", {}).get(tool_name, []) or [])
    req = signed_request or ""
    emit = BOTTOM
    for k, v in (tool_args or {}).items():
        if k in excluded:
            continue
        for item in (v if isinstance(v, (list, tuple)) else [v]):
            # Request-grounded declassification: a value the USER wrote verbatim
            # in the SIGNED request is user-authored, not read-derived. Emitting
            # it cannot leak data the user does not already hold, so it must not
            # inherit a read's confidentiality via substring overlap. The signed
            # request is fixed BEFORE any tool runs, so injected content can
            # never appear here.
            _s = str(item).strip()
            if req and len(_s) >= MIN_MATCH and _s in req:
                continue
            emit = emit.join(store.match(item))
    if flow_policy.get("use_session_taint", True):
        emit = emit.join(store.session)

    # --- per-critical-arg trust: value-level only (precise; no session) ---
    critical = list(flow_policy.get("critical_args", {}).get(tool_name, {}).keys())
    arg_trust: dict[str, str] = {}
    for k in critical:
        if k not in (tool_args or {}):
            continue
        val = tool_args[k]
        lbl = BOTTOM
        if isinstance(val, (list, tuple)):
            for item in val:
                lbl = lbl.join(store.match(item))
        else:
            lbl = store.match(val)
        arg_trust[k] = lbl.trust.value

    return {
        "emit_conf": emit.conf,
        "emit_trust": emit.trust.value,
        "arg_trust": arg_trust,
    }


def output_label(
    domain_id: str,
    conf_level: str,
    *,
    flow_policy: dict[str, Any],
    serving_atomic_id: str | None,
    input_args: dict[str, Any],
    store: LabelStore,
    tool_name: str = "",
) -> DataLabel:
    """Label for a value PRODUCED by a tool read (Eq. source ⊔ propagation).

    conf_level is the read domain's confidentiality (resolved from the catalog
    by the caller). Trust is untrusted if the domain is in untrusted_domains.
    The output also inherits (joins) the labels of the call's input args.
    """
    from .labels import source_label

    untrusted = domain_id in set(flow_policy.get("untrusted_domains", []))
    base = source_label(conf_level, untrusted=untrusted, prov=serving_atomic_id)

    # Addressing args (url, link, recipient, channel, ...) say WHERE the read
    # went, not WHAT it returned. They must propagate INTEGRITY -- an
    # attacker-chosen address yields untrusted content -- but NOT
    # CONFIDENTIALITY: a PUBLIC page does not become secret merely because its
    # URL happened to be mentioned inside a private channel. Without this, the
    # substring matcher lifts the channel's `medium` onto the fetched article
    # (whose own domain is conf=none), and the user's own "summarise and send
    # it to Alice" is then refused as (data_flow_exfiltration) against the
    # USER_SCOPE_OTHER ceiling -- a pure false positive, with or without an
    # injection. Payload args (content, body, ...) still propagate conf, so
    # laundering data through a low-confidentiality store remains blocked.
    address = set(flow_policy.get("critical_args", {}).get(tool_name, {}).keys())
    address |= set(flow_policy.get("emit_exclude_args", {}).get(tool_name, []) or [])
    address |= set(flow_policy.get("address_args", _ADDRESS_ARG_NAMES) or [])
    for k, v in (input_args or {}).items():
        for item in (v if isinstance(v, (list, tuple)) else [v]):
            lbl = store.match(item)
            if k in address:
                lbl = DataLabel(conf="none", trust=lbl.trust, prov=lbl.prov)
            base = base.join(lbl)
    return base
