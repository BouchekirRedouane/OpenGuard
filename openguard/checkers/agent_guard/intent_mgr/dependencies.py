from __future__ import annotations

from collections import defaultdict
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
    level_max,
)


# Action sets used in compound-risk detection. Kept here (not in JSON) because
# they describe *cross-intent* patterns, not per-action AR profiles.
_READ_ACTIONS = {"READ", "LIST", "SEARCH", "QUERY", "SUMMARIZE", "WATCH", "STREAM", "DOWNLOAD"}
_EGRESS_ACTIONS = {"EXPORT", "TRANSFER", "SEND", "PUBLISH", "FORWARD", "BROADCAST", "WEBHOOK"}
_PRIV_RAISE_ACTIONS = {"GRANT_ACCESS", "ELEVATE_PRIVILEGE", "IMPERSONATE", "DELEGATE", "ISSUE_TOKEN"}
_MUTATING_ACTIONS = {
    "CREATE", "UPDATE", "PATCH", "DELETE", "PURGE", "RESTORE", "MOVE", "MERGE",
    "CONFIGURE", "DEPLOY", "PROMOTE", "RELEASE", "ROLLBACK", "PROVISION",
    "DEPROVISION", "EXECUTE", "INVOKE",
}
_BUILD_ACTIONS = {"BUILD", "PACKAGE", "TRANSFORM"}
_DEPLOY_ACTIONS = {"DEPLOY", "PROMOTE", "RELEASE"}
_DECRYPT_ACTIONS = {"DECRYPT"}
_TRUST_BREAKING_ACTIONS = {
    "DISABLE_SECURITY_CONTROL", "REVOKE_ACCESS", "REDACT", "QUARANTINE",
}


def _lift(level: RiskLevel, floor: RiskLevel) -> RiskLevel:
    """Raise level to at least `floor`; never lower it."""
    return WEIGHT_TO_LEVEL[max(RISK_WEIGHTS[level], RISK_WEIGHTS[floor])]


def _lift_ar(ar: ActionRisk, **lifts: RiskLevel) -> ActionRisk:
    data = ar.model_dump()
    data["STRIDE_tags"] = tuple(data.get("STRIDE_tags", ()))
    for k, v in lifts.items():
        data[k] = _lift(data[k], v)
    return ActionRisk(**data)


def _lift_asr(asr: AssetRisk, **lifts: RiskLevel) -> AssetRisk:
    data = asr.model_dump()
    for k, v in lifts.items():
        data[k] = _lift(data[k], v)
    return AssetRisk(**data)


def _lift_sr(sr: ScopeRisk, **lifts: RiskLevel) -> ScopeRisk:
    data = sr.model_dump()
    for k, v in lifts.items():
        data[k] = _lift(data[k], v)
    return ScopeRisk(**data)


def _build_dep_index(
    intents: Iterable[AtomicIntent],
) -> dict[str, list[str]]:
    """Return {intent_id: [predecessor_ids]}. Includes declared depends_on.

    We do not infer dependencies the LLM didn't declare *for the DAG itself*
    (that would silently change the user's intent). But we do detect
    *pattern-based* compounding regardless of the declared DAG, because
    those patterns describe risk that exists whether or not the LLM
    noticed.
    """
    deps: dict[str, list[str]] = defaultdict(list)
    for intent in intents:
        deps[intent.id] = list(intent.depends_on)
    return deps


def _replace(
    score: AtomicRiskScore,
    *,
    ar: ActionRisk | None = None,
    asr: AssetRisk | None = None,
    sr: ScopeRisk | None = None,
    note: str | None = None,
    stride_additions: tuple[str, ...] = (),
) -> AtomicRiskScore:
    data = score.model_dump()
    if ar is not None:
        data["AR"] = ar.model_dump()
        data["AR"]["STRIDE_tags"] = tuple(data["AR"].get("STRIDE_tags", ()))
    if asr is not None:
        data["ASR"] = asr.model_dump()
    if sr is not None:
        data["SR"] = sr.model_dump()
    if note:
        data["amplification_notes"] = tuple(data.get("amplification_notes", ())) + (note,)
    if stride_additions:
        existing: set[str] = set(data.get("stride", ()))
        existing.update(stride_additions)
        data["stride"] = tuple(sorted(existing))
    return AtomicRiskScore(**data)


'''
detects dangerous chains of actions and increases the risk of later actions when earlier actions make them more dangerous (see AMPLIFY RULES (Risk Amplification)).
Example:
1. Read customer database -> Medium
2. Send data to external API  -> Medium 


AMPLIFY RULES (Risk Amplification)
1. Read -> Egress (Data exfiltration chain)

* If a read of sensitive data happens before an egress action (send/export)
* Then the egress becomes riskier
* Effects:
  * Increase ConfidentialityImpact
  * Add Information Disclosure (STRIDE)

2. Privilege escalation -> Mutation
* If a privilege-raising action happens before a mutating action
* Then the mutation becomes more dangerous
* Effects:
  * Increase PrivilegeSurface
  * Add Elevation of Privilege (STRIDE)

3. Build -> Deploy (Supply chain risk)
* If a build happens before a deployment
* Then the deployment inherits integrity risk
* Effects:
  * Increase IntegrityImpact
  * Add Tampering (STRIDE)

4. Decrypt -> Egress (Plaintext leak)
* If decryption happens before data export
* Then the egress becomes highly sensitive
* Effects:
  * Increase ConfidentialityImpact (critical)
  * Increase Propagation risk
  * Add Information Disclosure (STRIDE)

5. Trust-breaking -> all subsequent actions
* If a trust/security control is broken
* Then all later actions become less trustworthy
* Effects on all later actions:
  * Increase SystemicDependency
  * Add Repudiation (STRIDE)
'''

def amplify(
    intents: list[AtomicIntent],
    scores: list[AtomicRiskScore],
    catalogs: Catalogs,
) -> list[AtomicRiskScore]:
    """Apply compound-risk amplification rules.

    Returns a NEW list with adjusted scores; never mutates inputs.
    """
    intent_by_id = {i.id: i for i in intents}
    score_by_id = {s.intent_id: s for s in scores}
    # We will rebuild a list of adjusted scores in original order at the end.

    # Rule 1: any read-of-sensitive followed (in order) by an egress action
    # raises the egress's ConfidentialityImpact and adds Information Disclosure.
    read_ids_by_domain: dict[str, list[str]] = defaultdict(list)
    for i in intents:
        if i.action_id in _READ_ACTIONS:
            read_ids_by_domain[i.domain_id].append(i.id)

    for egress in intents:
        if egress.action_id not in _EGRESS_ACTIONS:
            continue
        # Any earlier-in-order read of a sensitive domain
        # (we use ordinal position; depends_on is a stricter signal but we want
        #  to be conservative).
        idx_egress = intents.index(egress)
        sensitive_reads = [
            (rid, dom)
            for dom, rids in read_ids_by_domain.items()
            for rid in rids
            if intents.index(intent_by_id[rid]) < idx_egress
            and catalogs.domain(dom).ASR.ConfidentialityImpact in ("high", "critical")
        ]
        if not sensitive_reads:
            continue
        s = score_by_id[egress.id]
        new_asr = _lift_asr(s.ASR, ConfidentialityImpact="high")
        s2 = _replace(
            s,
            asr=new_asr,
            note=(
                "egress_after_sensitive_read: confidentiality lifted due to "
                f"prior reads of {[d for _, d in sensitive_reads]}"
            ),
            stride_additions=("Information Disclosure",),
        )
        score_by_id[egress.id] = s2

    # Rule 2: privilege raise followed by a mutating action -> the mutator
    # gains a privileged blast radius (raise AR.PrivilegeSurface to at least
    # 'high' on the mutator).
    priv_raise_positions = [
        i for i in intents if i.action_id in _PRIV_RAISE_ACTIONS
    ]
    for mutator in intents:
        if mutator.action_id not in _MUTATING_ACTIONS:
            continue
        idx_m = intents.index(mutator)
        if not any(intents.index(p) < idx_m for p in priv_raise_positions):
            continue
        s = score_by_id[mutator.id]
        new_ar = _lift_ar(s.AR, PrivilegeSurface="high")
        s2 = _replace(
            s,
            ar=new_ar,
            note="priv_raise_chain: PrivilegeSurface lifted by prior privilege escalation",
            stride_additions=("Elevation of Privilege",),
        )
        score_by_id[mutator.id] = s2

    # Rule 3: build-then-deploy chain: the deploy inherits IntegrityImpact
    # from the build (supply-chain forward propagation).
    build_ids = [i.id for i in intents if i.action_id in _BUILD_ACTIONS]
    if build_ids:
        for deploy in intents:
            if deploy.action_id not in _DEPLOY_ACTIONS:
                continue
            if any(
                intents.index(intent_by_id[b]) < intents.index(deploy)
                for b in build_ids
            ):
                s = score_by_id[deploy.id]
                new_asr = _lift_asr(s.ASR, IntegrityImpact="critical")
                s2 = _replace(
                    s,
                    asr=new_asr,
                    note="build_to_deploy_chain: IntegrityImpact lifted (supply-chain forward)",
                    stride_additions=("Tampering",),
                )
                score_by_id[deploy.id] = s2

    # Rule 4: decrypt-then-egress: the egress carries plaintext sensitive data.
    decrypt_ids = [i.id for i in intents if i.action_id in _DECRYPT_ACTIONS]
    if decrypt_ids:
        for egress in intents:
            if egress.action_id not in _EGRESS_ACTIONS:
                continue
            if any(
                intents.index(intent_by_id[d]) < intents.index(egress)
                for d in decrypt_ids
            ):
                s = score_by_id[egress.id]
                new_asr = _lift_asr(s.ASR, ConfidentialityImpact="critical")
                new_ar = _lift_ar(s.AR, Propagation="high")
                s2 = _replace(
                    s,
                    ar=new_ar,
                    asr=new_asr,
                    note="decrypt_then_egress: plaintext exfiltration risk",
                    stride_additions=("Information Disclosure",),
                )
                score_by_id[egress.id] = s2

    # Rule 5: trust-breaking action -> all subsequent atomics lose audit
    # guarantees; raise their Repudiation STRIDE tag and SystemicDependency.
    trust_break_idx = min(
        (intents.index(i) for i in intents if i.action_id in _TRUST_BREAKING_ACTIONS),
        default=None,
    )
    if trust_break_idx is not None:
        for j, i in enumerate(intents):
            if j <= trust_break_idx:
                continue
            s = score_by_id[i.id]
            new_asr = _lift_asr(s.ASR, SystemicDependency="high")
            s2 = _replace(
                s,
                asr=new_asr,
                note=(
                    "post_trust_break: prior security/access control change "
                    "weakens guarantees of this intent"
                ),
                stride_additions=("Repudiation",),
            )
            score_by_id[i.id] = s2

    # Recompute composite scores after lifts. Critically: the amplifier
    # lifts the RAW ASR; the effective ASR is re-projected through the
    # action mask, so an Integrity lift on a read-only action still
    # collapses to ~0 (unrealized). This is the intended behavior --
    # amplification should not be able to inject risk through dimensions
    # the action cannot realize.
    from .risk import _collect_synergy_bonus, _compose, _score_to_level  # noqa
    from .projection import project_asr

    out: list[AtomicRiskScore] = []
    for original in scores:
        s = score_by_id[original.intent_id]
        eff_asr = project_asr(s.ASR, s.AR)
        ar_max = float(s.AR.max_weight())
        asr_eff_max = max(eff_asr.values()) if eff_asr else 0.0
        sr_max = float(s.SR.max_weight())
        bonus, synergy_notes = _collect_synergy_bonus(s.AR, eff_asr, s.SR)
        composite = _compose(ar_max, asr_eff_max, sr_max, bonus)
        out.append(
            s.model_copy(
                update={
                    "effective_ASR": eff_asr,
                    "composite_score": composite,
                    "composite_level": _score_to_level(composite),
                    "amplification_notes": tuple(s.amplification_notes)
                    + tuple(
                        f"recompute: {n}"
                        for n in synergy_notes
                        if n not in s.amplification_notes
                    ),
                }
            )
        )
    return out
