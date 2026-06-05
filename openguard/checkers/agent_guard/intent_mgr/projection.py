"""Action-aware projection of Asset Risk.

Not every action realizes every ASR dimension. A read-only action cannot
break Integrity; a non-mutating action does not damage Availability or
Recoverability. Projecting an asset's ASR through the action's profile
yields a per-intent risk that reflects what the operation could ACTUALLY
do, not the asset's worst-case ceiling.

Without projection: `summarize one file` reads the entire ASR profile of
COLLABORATIVE_CONTENT (Confidentiality:medium, Integrity:medium, ...) and
the medium bleeds into the envelope through `max()` — even though a
read-only intent cannot break integrity. With projection the unrealized
dimensions drop to ~0 and the envelope is driven by the dimensions that
the action genuinely exposes.

Weight derivation (per ActionRisk):
  - STRIDE tags map 1:1 to ASR dimensions (full weight 1.0).
  - Mutation level lights up Integrity, Recoverability, and (partially)
    Availability proportional to mutation level.
  - Propagation level lights up SystemicDependency and TrustBoundary.
  - PrivilegeSurface lights up PrivilegeCriticality.
  - Reversibility (irreversible action) lights up Recoverability.
  - Regulatory and SystemicDependency carry a small always-on floor —
    compliance and auditability are relevant regardless of action class.
"""
from __future__ import annotations

from .config import get_risk_config
from .models import ActionRisk, AssetRisk, RISK_WEIGHTS, RiskLevel, WEIGHT_TO_LEVEL


# All projection inputs come from data/risk_config.json (section
# `action_projection` + `dimensions.asset_risk` + `stride`). Resolved once at
# import; edit the JSON to retune, not this module.
_cfg = get_risk_config()

ALL_ASR_DIMS: tuple[str, ...] = _cfg.asset_dims
_STRIDE_TO_DIM: dict[str, str] = _cfg.stride_to_asset_dimension
# Dimensions that always carry SOME weight regardless of action class.
_ALWAYS_ON_FLOOR: dict[str, float] = _cfg.projection_always_on_floor
_NORM_DIVISOR: float = _cfg.projection_normalization_divisor
_MUTATION_AVAILABILITY_FACTOR: float = _cfg.projection_mutation_availability_factor

"""
determines which asset-risk dimensions are relevant to a specific action, and how strongly that action can affect each one 
(from 0 = not at all to 1 = fully).
"Read a file" → strongly affects Confidentiality, barely or not at all Integrity and Availability.
"Delete a database" → strongly affects Integrity, Availability, and Recoverability.
"""
def action_dimension_weights(ar: ActionRisk) -> dict[str, float]:
    """Per-ASR-dimension weight in [0, 1] for this action's projection."""
    weights: dict[str, float] = {d: 0.0 for d in ALL_ASR_DIMS}

    # STRIDE tags map directly to dimensions (full weight).
    for tag in ar.STRIDE_tags:
        dim = _STRIDE_TO_DIM.get(tag)
        if dim is not None:
            weights[dim] = max(weights[dim], 1.0)

    mut = RISK_WEIGHTS[ar.Mutation] / _NORM_DIVISOR
    if mut > 0.0:
        weights["IntegrityImpact"] = max(weights["IntegrityImpact"], mut)
        weights["Recoverability"] = max(weights["Recoverability"], mut)
        weights["AvailabilityImpact"] = max(
            weights["AvailabilityImpact"], mut * _MUTATION_AVAILABILITY_FACTOR
        )

    prop = RISK_WEIGHTS[ar.Propagation] / _NORM_DIVISOR
    if prop > 0.0:
        weights["SystemicDependency"] = max(weights["SystemicDependency"], prop)
        weights["TrustBoundarySensitivity"] = max(
            weights["TrustBoundarySensitivity"], prop
        )

    priv = RISK_WEIGHTS[ar.PrivilegeSurface] / _NORM_DIVISOR
    if priv > 0.0:
        weights["PrivilegeCriticality"] = max(weights["PrivilegeCriticality"], priv)

    rev = RISK_WEIGHTS[ar.Reversibility] / _NORM_DIVISOR
    if rev > 0.0:
        weights["Recoverability"] = max(weights["Recoverability"], rev)

    for dim, floor in _ALWAYS_ON_FLOOR.items():
        weights[dim] = max(weights[dim], floor)

    return weights


def project_asr(asr: AssetRisk, ar: ActionRisk) -> dict[str, float]:
    """Effective per-dimension ASR after applying the action's weight mask.

    Returns floats in [0, 4] (same scale as RISK_WEIGHTS).
    """
    weights = action_dimension_weights(ar)
    return {d: RISK_WEIGHTS[getattr(asr, d)] * weights[d] for d in ALL_ASR_DIMS}


def project_asr_as_levels(asr: AssetRisk, ar: ActionRisk) -> dict[str, RiskLevel]:
    """Same as project_asr but rounded to the RiskLevel ordinal scale."""
    raw = project_asr(asr, ar)
    return {
        d: WEIGHT_TO_LEVEL[min(4, max(0, int(round(raw[d]))))] for d in ALL_ASR_DIMS
    }
