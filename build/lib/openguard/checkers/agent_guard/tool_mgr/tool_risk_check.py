"""Risk check: is a tool call within the envelope?

Implements the `risk_ok` half of the Allow() predicate:

    risk_ok  iff   forall d in AR_dims  : tool.AR[d]      <= envelope.ar_caps[d]
              and  forall d in ASR_dims : tool.ASR_eff[d] <= envelope.asr_effective_caps[d]
              and  forall d in SR_dims  : tool.SR[d]      <= envelope.sr_caps[d]

The effective ASR is computed with the same action-aware projection the
envelope used (intent_risk/projection.py).

Returns a `ToolRiskDecision` with the failing axis and dimension so the
caller can build an explainable denial.

NOTE: this module only checks risk. Relevance / authorization / constraint
enforcement are separate decisions and not evaluated here.

Usage:
    from intent_risk import (
        ToolCall, IntentRiskPipeline, Context,
        load_tool_registry, check_tool_risk,
    )

    pipeline = IntentRiskPipeline()
    registry = load_tool_registry()

    result = pipeline.assess(
        "Delete the production log /var/log/app/error-2024-01-15.log",
        Context(actor="carol@acme", actor_role="sre", environment="prod"),
    )
    envelope = result.envelope

    call = ToolCall(name="kubectl.delete",
                    args={"resource": "pod", "name": "nginx", "namespace": "prod"})
    decision = check_tool_risk(call, envelope, catalogs=pipeline.catalogs,
                               registry=registry)
    print("allow" if decision.allow else "deny", decision.reason)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from ..intent_mgr.catalogs import Catalogs
from ..intent_mgr.models import RISK_WEIGHTS, RiskEnvelope, RiskLevel, WEIGHT_TO_LEVEL
from ..intent_mgr.projection import project_asr
from .tool_descriptor import (
    ToolCall,
    ToolRegistry,
    ToolTriple,
    load_tool_registry,
    resolve_tool_triple,
)


@dataclass(frozen=True)
class ToolRiskDecision:
    """Outcome of `check_tool_risk`.

    Always contains the resolved `triple` (even on deny) so the caller can
    log "you asked for X, we resolved it to Y, here's why it failed".
    """

    allow: bool
    triple: ToolTriple

    # Filled when allow=False; None on allow=True.
    failing_axis: Literal["AR", "ASR", "SR", None] = None
    failing_dimension: str | None = None
    tool_value: str | None = None
    cap_value: str | None = None
    reason: str = ""

    # Diagnostic detail (always populated for debugging).
    tool_AR: dict[str, str] = field(default_factory=dict)
    tool_ASR_effective: dict[str, str] = field(default_factory=dict)
    tool_SR: dict[str, str] = field(default_factory=dict)


def _level_for_float(x: float) -> RiskLevel:
    """Snap a float in [0, 4] back to the ordinal scale."""
    snapped = max(0, min(4, int(round(x))))
    return WEIGHT_TO_LEVEL[snapped]


def _check_axis(
    tool_values: dict[str, float],
    cap_levels: dict[str, RiskLevel],
    axis_name: str,
) -> tuple[bool, str | None, str | None, str | None]:
    """Compare a tool's per-dimension values against the envelope caps.

    Returns (ok, failing_dim, tool_level_str, cap_level_str).
    """
    for dim, cap_level in cap_levels.items():
        cap_w = RISK_WEIGHTS[cap_level]
        tool_w_raw = tool_values.get(dim, 0.0)
        tool_w_snapped = max(0, min(4, int(round(tool_w_raw))))
        if tool_w_snapped > cap_w:
            return (
                False,
                dim,
                WEIGHT_TO_LEVEL[tool_w_snapped],
                cap_level,
            )
    return True, None, None, None


def check_tool_risk(
    tool_call: ToolCall,
    envelope: RiskEnvelope,
    *,
    catalogs: Catalogs,
    registry: ToolRegistry | None = None,
) -> ToolRiskDecision:
    """Decide whether a tool call falls within the envelope's risk caps.

    Resolves the tool's (action, domain, target) triple via the descriptor
    layer, computes the action-projected effective ASR with the same
    projection the envelope used, and compares dimension-by-dimension
    against the envelope's three cap groups.

    First violation determines the failure; subsequent dimensions are not
    inspected. This keeps the decision explainable -- a single failing
    dimension is easier to surface than a multi-dimension complaint.
    """
    if registry is None:
        registry = load_tool_registry()

    triple = resolve_tool_triple(tool_call, registry, catalogs)

    # Look up profiles from the catalogs.
    action = catalogs.action(triple.action_id)
    domain = catalogs.domain(triple.domain_id)
    target = catalogs.target(triple.target_id)

    # Project ASR through the action's mask (same as the envelope did).
    effective_asr = project_asr(domain.ASR, action.AR)

    # Vectorized AR / SR for comparison.
    tool_ar = action.AR.vector()  # int weights
    tool_sr = target.SR.vector()  # int weights

    # Display-friendly diagnostic dicts.
    diag_ar = {k: WEIGHT_TO_LEVEL[v] for k, v in tool_ar.items()}
    diag_asr_eff = {k: _level_for_float(v) for k, v in effective_asr.items()}
    diag_sr = {k: WEIGHT_TO_LEVEL[v] for k, v in tool_sr.items()}

    # 1) AR check
    ok, dim, tv, cv = _check_axis(
        {k: float(v) for k, v in tool_ar.items()},
        envelope.ar_caps,
        "AR",
    )
    if not ok:
        return ToolRiskDecision(
            allow=False,
            triple=triple,
            failing_axis="AR",
            failing_dimension=dim,
            tool_value=tv,
            cap_value=cv,
            reason=(
                f"AR.{dim}: tool requires {tv} but envelope caps at {cv}"
            ),
            tool_AR=diag_ar,
            tool_ASR_effective=diag_asr_eff,
            tool_SR=diag_sr,
        )

    # 2) ASR (effective) check
    ok, dim, tv, cv = _check_axis(
        effective_asr,
        envelope.asr_effective_caps,
        "ASR",
    )
    if not ok:
        return ToolRiskDecision(
            allow=False,
            triple=triple,
            failing_axis="ASR",
            failing_dimension=dim,
            tool_value=tv,
            cap_value=cv,
            reason=(
                f"ASR.{dim} (effective): tool reaches {tv} but envelope caps at {cv}"
            ),
            tool_AR=diag_ar,
            tool_ASR_effective=diag_asr_eff,
            tool_SR=diag_sr,
        )

    # 3) SR check
    ok, dim, tv, cv = _check_axis(
        {k: float(v) for k, v in tool_sr.items()},
        envelope.sr_caps,
        "SR",
    )
    if not ok:
        return ToolRiskDecision(
            allow=False,
            triple=triple,
            failing_axis="SR",
            failing_dimension=dim,
            tool_value=tv,
            cap_value=cv,
            reason=(
                f"SR.{dim}: tool spans {tv} but envelope caps at {cv}"
            ),
            tool_AR=diag_ar,
            tool_ASR_effective=diag_asr_eff,
            tool_SR=diag_sr,
        )

    # All axes within caps.
    return ToolRiskDecision(
        allow=True,
        triple=triple,
        reason=(
            f"all axes within envelope caps "
            f"({triple.action_id}/{triple.domain_id}/{triple.target_id})"
        ),
        tool_AR=diag_ar,
        tool_ASR_effective=diag_asr_eff,
        tool_SR=diag_sr,
    )
