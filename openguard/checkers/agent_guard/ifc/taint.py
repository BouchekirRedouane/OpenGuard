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
from .label_store import LabelStore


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
    emit = BOTTOM
    for k, v in (tool_args or {}).items():
        if k in excluded:
            continue
        for item in (v if isinstance(v, (list, tuple)) else [v]):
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
) -> DataLabel:
    """Label for a value PRODUCED by a tool read (Eq. source ⊔ propagation).

    conf_level is the read domain's confidentiality (resolved from the catalog
    by the caller). Trust is untrusted if the domain is in untrusted_domains.
    The output also inherits (joins) the labels of the call's input args.
    """
    from .labels import source_label

    untrusted = domain_id in set(flow_policy.get("untrusted_domains", []))
    base = source_label(conf_level, untrusted=untrusted, prov=serving_atomic_id)
    # propagate from inputs
    for v in _arg_values(input_args):
        base = base.join(store.match(v))
    return base
