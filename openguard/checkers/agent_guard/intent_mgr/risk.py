"""Atomic risk scoring.

Given an AtomicIntent and the loaded catalogs, compute its (AR, ASR, SR)
profile and an aggregate scalar `composite_score`.

Two changes from v1 (action-blind, max-based):

1. **Action-aware projection of ASR.** The asset's worst-case ASR is
   masked by the action's profile (see projection.py). A read-only intent
   no longer pays Integrity/Recoverability risk it cannot realize. The
   `effective_ASR` is stored on the AtomicRiskScore for audit.

2. **Average + synergy composition** instead of pure max. The composite
   score is the mean of (AR_max, ASR_eff_max, SR_max) plus bounded synergy
   bonuses when high-risk dimensions co-occur across axes. Naturally
   handles "low x any x any -> low" while still escalating to critical
   when multiple axes are jointly bad.

The synergy bonus is bounded so the final composite cannot escape the 0..4
scale unless all three axes are already near 4.
"""
from __future__ import annotations

from typing import Iterable

from .catalogs import Catalogs
from .models import (
    ActionRisk,
    AssetRisk,
    AtomicIntent,
    AtomicRiskScore,
    RISK_WEIGHTS,
    RiskLevel,
    ScopeRisk,
    WEIGHT_TO_LEVEL,
)
from .projection import project_asr


# Synergy pairs operate on the EFFECTIVE ASR (post-projection) so that
# unrealized dimensions cannot contribute bonuses.

_AR_ASR_SYNERGIES: tuple[tuple[str, str, str], ...] = (
    ("Mutation", "IntegrityImpact", "mutation_on_integrity_critical_asset"),
    ("PrivilegeSurface", "PrivilegeCriticality", "privileged_action_on_privileged_asset"),
    ("Propagation", "SystemicDependency", "propagating_action_on_systemic_asset"),
    ("Reversibility", "Recoverability", "irreversible_action_on_unrecoverable_asset"),
    ("Propagation", "TrustBoundarySensitivity", "propagation_across_trust_boundary"),
)

_AR_SR_SYNERGIES: tuple[tuple[str, str, str], ...] = (
    ("Mutation", "Cardinality", "mass_mutation"),
    ("Propagation", "Breadth", "broad_propagation"),
    ("Reversibility", "Cardinality", "irreversible_mass_effect"),
    ("PrivilegeSurface", "CrossBoundaryEffect", "privileged_cross_boundary"),
)

_ASR_SR_SYNERGIES: tuple[tuple[str, str, str], ...] = (
    ("ConfidentialityImpact", "CrossBoundaryEffect", "confidential_data_crossing_boundary"),
    ("IntegrityImpact", "Cardinality", "integrity_critical_at_scale"),
)


def _pair_bonus(a_weight: float, b_weight: float) -> float:
    """Bounded synergy bonus.

    Activates only when BOTH sides are >= 3 (high or critical). The bonus
    scales with how high both sides are, capped at 0.6 so two near-critical
    inputs can push a 3.3 composite to ~3.9 but not blow past 4.0.
    """
    if a_weight < 3.0 or b_weight < 3.0:
        return 0.0
    return min(0.6, ((a_weight - 2.0) * (b_weight - 2.0)) * 0.1 + 0.2)



"""
looks for combinations of risks that are dangerous together and adds extra risk points when they occur simultaneously.
Simply Find dangerous risk combinations and add extra points because those combinations are more hazardous than a simple average would suggest.
"""
def _collect_synergy_bonus(
    ar: ActionRisk,
    asr_eff: dict[str, float],
    sr: ScopeRisk,
) -> tuple[float, list[str]]:
    """Sum the active synergy bonuses for the (AR, effective ASR, SR)
    triple. Operates on the EFFECTIVE ASR, not the raw one."""
    ar_v = ar.vector()
    sr_v = sr.vector()

    notes: list[str] = []
    total = 0.0

    for a, b, label in _AR_ASR_SYNERGIES:
        bonus = _pair_bonus(ar_v[a], asr_eff[b])
        if bonus > 0.0:
            notes.append(f"{label} (+{bonus:.2f})")
            total += bonus

    for a, b, label in _AR_SR_SYNERGIES:
        bonus = _pair_bonus(ar_v[a], sr_v[b])
        if bonus > 0.0:
            notes.append(f"{label} (+{bonus:.2f})")
            total += bonus

    for a, b, label in _ASR_SR_SYNERGIES:
        bonus = _pair_bonus(asr_eff[a], sr_v[b])
        if bonus > 0.0:
            notes.append(f"{label} (+{bonus:.2f})")
            total += bonus

    return total, notes


def _score_to_level(score: float) -> RiskLevel:
    # Round-half-up snap into the 5-level scale, clamped to [0, 4].
    snapped = max(0, min(4, int(score + 0.5)))
    return WEIGHT_TO_LEVEL[snapped]


def _compose(
    ar_max: float, asr_eff_max: float, sr_max: float, bonus: float
) -> float:
    """Composite = mean(AR_max, ASR_eff_max, SR_max) + bonus, clamped to [0, 4]."""
    base = (ar_max + asr_eff_max + sr_max) / 3.0
    return min(4.0, max(0.0, base + bonus))


def score_atomic(intent: AtomicIntent, catalogs: Catalogs) -> AtomicRiskScore:
    """Resolve catalog entries and compute the atomic risk score with
    action-aware projection."""


    # print(f"Scoring intent {intent.id} with action {intent.action_id}, domain {intent.domain_id}, target {intent.target_id}")
    
    action = catalogs.action(intent.action_id)
    domain = catalogs.domain(intent.domain_id)
    target = catalogs.target(intent.target_id)

    ar, asr, sr = action.AR, domain.ASR, target.SR

    effective_asr = project_asr(asr, ar)
    # print(f"Raw ASR: {asr}, Effective ASR after projection: {effective_asr}")

    ar_max = float(ar.max_weight())
    asr_eff_max = max(effective_asr.values()) if effective_asr else 0.0
    sr_max = float(sr.max_weight())

    bonus, synergy_notes = _collect_synergy_bonus(ar, effective_asr, sr)

    composite = _compose(ar_max, asr_eff_max, sr_max, bonus)
    
    composite_level = _score_to_level(composite)

    rationale_parts = [
        f"action={action.id} (AR max={ar_max:.0f})",
        f"domain={domain.id} (ASR raw max={asr.max_weight()}, eff max={asr_eff_max:.2f})",
        f"target={target.id} (SR max={sr_max:.0f})",
        f"mean={ar_max + asr_eff_max + sr_max:.2f}/3={composite - bonus:.2f}",
    ]
    if synergy_notes:
        rationale_parts.append("synergies=" + ", ".join(synergy_notes))
    rationale = "; ".join(rationale_parts)

    return AtomicRiskScore(
        intent_id=intent.id,
        action_id=action.id,
        domain_id=domain.id,
        target_id=target.id,
        AR=ar,
        ASR=asr,
        SR=sr,
        effective_ASR=effective_asr,
        composite_score=composite,
        composite_level=composite_level,
        stride=tuple(ar.STRIDE_tags),
        rationale=rationale,
        amplification_notes=tuple(synergy_notes),
    )


def score_all(
    intents: Iterable[AtomicIntent], catalogs: Catalogs
) -> list[AtomicRiskScore]:
    return [score_atomic(i, catalogs) for i in intents]
