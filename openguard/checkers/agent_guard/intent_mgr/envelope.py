"""Composite-intent risk envelope builder.

Given a list of AtomicRiskScore (post-amplification) and an optional
ContextRisk, produce the final RiskEnvelope -- the Intent Risk Envelope.

Three things this module computes:

1. **Per-axis caps** (AR / raw ASR / effective ASR / SR): the
   dimension-wise maximum across all atomic intents. The envelope
   describes 'the user implicitly authorized at most this much' on each
   axis. The effective-ASR caps are usually the right thing to read --
   they're what the action actually realizes.

2. **Per-dimension envelope** (Confidentiality / Integrity / Availability
   / Privilege / Recovery / Boundary / Compliance): a user-facing
   breakdown derived from the EFFECTIVE ASR and AR.PrivilegeSurface,
   max'd across atomics. This is the actionable summary -- 'the request
   exposes low Confidentiality and no Integrity' is more useful than
   'overall: medium'.

3. **Context Risk** is attached if provided. CR is informational; the
   envelope does NOT add it to overall_score (per the framework's
   separation of risk estimation from authorization).
"""
from __future__ import annotations

from typing import Iterable

from .catalogs import Catalogs
from .models import (
    AtomicRiskScore,
    Constraint,
    Context,
    ContextRisk,
    PER_DIMENSION_KEYS,
    RISK_WEIGHTS,
    RiskEnvelope,
    RiskLevel,
    WEIGHT_TO_LEVEL,
)


_AR_DIMS = ("Reversibility", "Mutation", "Propagation", "PrivilegeSurface")
_ASR_DIMS = (
    "ConfidentialityImpact",
    "IntegrityImpact",
    "AvailabilityImpact",
    "PrivilegeCriticality",
    "TrustBoundarySensitivity",
    "RegulatorySensitivity",
    "Recoverability",
    "SystemicDependency",
)
_SR_DIMS = ("Cardinality", "Breadth", "Ambiguity", "CrossBoundaryEffect")


def _max_levels(levels: Iterable[RiskLevel]) -> RiskLevel:
    weights = [RISK_WEIGHTS[l] for l in levels]
    return WEIGHT_TO_LEVEL[max(weights)] if weights else "none"


def _max_floats_as_level(values: Iterable[float]) -> RiskLevel:
    """Snap a max-of-floats into the 5-level ordinal scale."""
    vs = list(values)
    if not vs:
        return "none"
    v = max(vs)
    snapped = max(0, min(4, int(round(v))))
    return WEIGHT_TO_LEVEL[snapped]


def _ar_caps(scores: list[AtomicRiskScore]) -> dict[str, RiskLevel]:
    return {
        dim: _max_levels([getattr(s.AR, dim) for s in scores]) for dim in _AR_DIMS
    }


def _asr_caps(scores: list[AtomicRiskScore]) -> dict[str, RiskLevel]:
    return {
        dim: _max_levels([getattr(s.ASR, dim) for s in scores]) for dim in _ASR_DIMS
    }


def _asr_effective_caps(scores: list[AtomicRiskScore]) -> dict[str, RiskLevel]:
    return {
        dim: _max_floats_as_level([s.effective_ASR.get(dim, 0.0) for s in scores])
        for dim in _ASR_DIMS
    }


def _sr_caps(scores: list[AtomicRiskScore]) -> dict[str, RiskLevel]:
    return {
        dim: _max_levels([getattr(s.SR, dim) for s in scores]) for dim in _SR_DIMS
    }


def _per_dimension(scores: list[AtomicRiskScore]) -> dict[str, RiskLevel]:
    """User-facing CIA + Privilege + Recovery + Boundary + Compliance
    breakdown. Derived from EFFECTIVE ASR (post action projection) so the
    breakdown reflects what the request can actually realize, not the
    asset's worst-case profile."""
    if not scores:
        return {k: "none" for k in PER_DIMENSION_KEYS}

    # Confidentiality: effective ConfidentialityImpact across atomics.
    conf = _max_floats_as_level(
        s.effective_ASR.get("ConfidentialityImpact", 0.0) for s in scores
    )
    # Integrity: effective IntegrityImpact.
    integ = _max_floats_as_level(
        s.effective_ASR.get("IntegrityImpact", 0.0) for s in scores
    )
    # Availability: effective AvailabilityImpact.
    avail = _max_floats_as_level(
        s.effective_ASR.get("AvailabilityImpact", 0.0) for s in scores
    )
    # Privilege: AR.PrivilegeSurface and effective ASR.PrivilegeCriticality.
    priv_values: list[float] = []
    for s in scores:
        priv_values.append(float(RISK_WEIGHTS[s.AR.PrivilegeSurface]))
        priv_values.append(s.effective_ASR.get("PrivilegeCriticality", 0.0))
    priv = _max_floats_as_level(priv_values)
    # Recovery: effective Recoverability (irrecoverability).
    rec = _max_floats_as_level(
        s.effective_ASR.get("Recoverability", 0.0) for s in scores
    )
    # Boundary: ASR.TrustBoundarySensitivity (eff) * SR.CrossBoundaryEffect.
    bound_values: list[float] = []
    for s in scores:
        tb = s.effective_ASR.get("TrustBoundarySensitivity", 0.0)
        cb = float(RISK_WEIGHTS[s.SR.CrossBoundaryEffect])
        # Multiplicative-style: presence on both sides amplifies; either
        # alone caps the realized risk.
        bound_values.append(max(tb, cb) * (0.5 + 0.125 * min(tb, cb)))
    bound = _max_floats_as_level(bound_values)
    # Compliance: effective RegulatorySensitivity.
    comp = _max_floats_as_level(
        s.effective_ASR.get("RegulatorySensitivity", 0.0) for s in scores
    )

    return {
        "Confidentiality": conf,
        "Integrity": integ,
        "Availability": avail,
        "Privilege": priv,
        "Recovery": rec,
        "Boundary": bound,
        "Compliance": comp,
    }


def build_envelope(
    scores: list[AtomicRiskScore],
    constraints: list[Constraint],
    context: Context,
    catalogs: Catalogs,
    context_risk: ContextRisk | None = None,
) -> RiskEnvelope:
    if not scores:
        return RiskEnvelope(
            overall_level="none",
            overall_score=0.0,
            per_dimension={k: "none" for k in PER_DIMENSION_KEYS},
            ar_caps={k: "none" for k in _AR_DIMS},
            asr_caps={k: "none" for k in _ASR_DIMS},
            asr_effective_caps={k: "none" for k in _ASR_DIMS},
            sr_caps={k: "none" for k in _SR_DIMS},
            context_risk=context_risk,
            required_constraints=tuple(constraints),
            atomic_envelopes=tuple(),
            stride_summary=tuple(),
            rationale="empty intent: zero envelope",
        )

    overall_score = max(s.composite_score for s in scores)
    overall_level = WEIGHT_TO_LEVEL[max(0, min(4, int(overall_score + 0.5)))]

    ar_caps = _ar_caps(scores)
    asr_caps = _asr_caps(scores)
    asr_effective_caps = _asr_effective_caps(scores)
    sr_caps = _sr_caps(scores)
    per_dim = _per_dimension(scores)

    stride_summary = tuple(sorted({tag for s in scores for tag in s.stride}))

    rationale_lines = [
        f"overall_level={overall_level} overall_score={overall_score:.2f}",
        f"per_dimension={per_dim}",
        f"ar_caps={ar_caps}",
        f"asr_caps_raw={asr_caps}",
        f"asr_caps_effective={asr_effective_caps}",
        f"sr_caps={sr_caps}",
    ]
    if context.environment:
        rationale_lines.append(f"context_env={context.environment}")
    if context_risk is not None:
        rationale_lines.append(
            f"context_risk={context_risk.vector()} "
            f"auth={context_risk.AuthorizationStatus}"
        )
    if stride_summary:
        rationale_lines.append("stride=" + ",".join(stride_summary))

    return RiskEnvelope(
        overall_level=overall_level,
        overall_score=overall_score,
        per_dimension=per_dim,
        ar_caps=ar_caps,
        asr_caps=asr_caps,
        asr_effective_caps=asr_effective_caps,
        sr_caps=sr_caps,
        context_risk=context_risk,
        required_constraints=tuple(constraints),
        atomic_envelopes=tuple(scores),
        stride_summary=stride_summary,
        rationale="\n".join(rationale_lines),
    )
