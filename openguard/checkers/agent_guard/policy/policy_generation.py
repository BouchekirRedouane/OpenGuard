from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..intent_mgr.catalogs import Catalogs 

from ..intent_mgr.models import (
    IntentRiskAssessmentResult,
    Constraint,
    Context,
    RISK_WEIGHTS,
    RiskEnvelope,
    RiskLevel, 
)
from ..intent_mgr.projection import project_asr_as_levels


logger = logging.getLogger(__name__)


BUNDLE_VERSION = "1.0"
_DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "rules.rego"


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyBundle:
    """Self-contained OPA policy bundle.

    Attributes:
      rules_rego: the static framework Rego policy. Identical across
        requests of the same framework version; can be loaded into OPA
        once at startup.
      data_json: per-request facts (envelope, atomic intents with their
        relevant sets, required constraints, context, context risk,
        catalog subset, pre-computed effective-ASR lookup table).
      metadata: provenance and traceability fields.
    """

    rules_rego: str
    data_json: dict[str, Any]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def generate_policy_bundle(
    assessment: IntentRiskAssessmentResult,
    catalogs: Catalogs,
    *,
    rules_path: Path | str | None = None,
    include_full_catalog: bool = False,
) -> PolicyBundle:
    """Build a PolicyBundle from an AssessmentResult.

    Args:
      assessment: output of `IntentRiskPipeline.assess(...)`.
      catalogs:   catalogs used to build the assessment, typically
        `pipeline.catalogs`.
      rules_path: path to a custom rules.rego (default: the package's
        shipped policy at intent_risk/data/rules.rego).
      include_full_catalog: when True, ships the full action/domain/
        target catalogs in data.json. Default False ships only the
        touched + fail-safe subset (much smaller; usually right).

    Returns:
      A PolicyBundle ready to write to disk or feed into OPA.

    Raises:
      FileNotFoundError: if rules.rego cannot be located.
      ValueError: if the assessment references catalog ids that do not
        exist in `catalogs` (indicates a stale bundle or wrong catalogs).
    """
    _validate_assessment(assessment, catalogs)

    if not assessment.relevant_sets_by_atomic:
        logger.warning(
            "AssessmentResult.relevant_sets_by_atomic is empty; the generated "
            "bundle will reject every tool call on the relevance conjunct. "
            "Build the pipeline with use_relevance=True and ensure the "
            "embedding retriever is available."
        )

    rules_rego = _load_rules_rego(rules_path)
    data_json = _build_data_json(
        assessment, catalogs, include_full_catalog=include_full_catalog
    )
    metadata = _build_metadata(assessment, data_json)

    logger.info(
        "policy bundle generated: %d actions, %d domains, %d targets "
        "in catalog subset; %d (action, domain) pairs in effective_asr table",
        len(data_json["catalogs"]["actions"]),
        len(data_json["catalogs"]["domains"]),
        len(data_json["catalogs"]["targets"]),
        sum(len(v) for v in data_json["effective_asr"].values()),
    )
    return PolicyBundle(
        rules_rego=rules_rego, data_json=data_json, metadata=metadata
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def _validate_assessment(
    assessment: IntentRiskAssessmentResult, catalogs: Catalogs
) -> None:
    """Check that every catalog id referenced by the assessment exists.

    This catches the case where the assessment was produced against a
    different catalog version than the one we're shipping in the bundle.
    """
    bad: list[str] = []
    for atomic in assessment.intent.atomic_intents:
        if not catalogs.has_action(atomic.action_id):
            bad.append(f"atomic {atomic.id}: action_id {atomic.action_id!r}")
        if not catalogs.has_domain(atomic.domain_id):
            bad.append(f"atomic {atomic.id}: domain_id {atomic.domain_id!r}")
        if not catalogs.has_target(atomic.target_id):
            bad.append(f"atomic {atomic.id}: target_id {atomic.target_id!r}")
    for atomic_id, rs in assessment.relevant_sets_by_atomic.items():
        for aid in rs.action_ids:
            if not catalogs.has_action(aid):
                bad.append(f"rel_sets[{atomic_id}].action {aid!r}")
        for did in rs.domain_ids:
            if not catalogs.has_domain(did):
                bad.append(f"rel_sets[{atomic_id}].domain {did!r}")
        for tid in rs.target_ids:
            if not catalogs.has_target(tid):
                bad.append(f"rel_sets[{atomic_id}].target {tid!r}")
    if bad:
        raise ValueError(
            "AssessmentResult references catalog ids missing from the "
            "supplied catalogs (likely a version mismatch):\n  - "
            + "\n  - ".join(bad)
        )


def _load_rules_rego(rules_path: Path | str | None) -> str:
    p = Path(rules_path) if rules_path is not None else _DEFAULT_RULES_PATH
    if not p.exists():
        raise FileNotFoundError(
            f"rules.rego not found at {p}. Either pass an explicit "
            f"rules_path or ensure the package data directory is installed."
        )
    return p.read_text(encoding="utf-8")


def _collect_touched_ids(
    assessment: IntentRiskAssessmentResult, catalogs: Catalogs
) -> tuple[set[str], set[str], set[str]]:
    """Union of all catalog ids referenced by the assessment, plus fail-safe.

    Includes:
      - each atomic's own (action, domain, target) triple
      - each atomic's relevant_actions / relevant_domains / relevant_targets
      - the fail-safe domain / target ids (always present)
    """
    actions: set[str] = set()
    domains: set[str] = set()
    targets: set[str] = set()
    for atomic in assessment.intent.atomic_intents:
        actions.add(atomic.action_id)
        domains.add(atomic.domain_id)
        targets.add(atomic.target_id)
    for rs in assessment.relevant_sets_by_atomic.values():
        actions.update(rs.action_ids)
        domains.update(rs.domain_ids)
        targets.update(rs.target_ids)
    domains.add(catalogs.UNKNOWN_DOMAIN_FALLBACK)
    targets.add(catalogs.UNKNOWN_TARGET_FALLBACK)
    return actions, domains, targets


def _build_data_json(
    assessment: IntentRiskAssessmentResult,
    catalogs: Catalogs,
    *,
    include_full_catalog: bool,
) -> dict[str, Any]:
    if include_full_catalog:
        action_ids = set(catalogs.all_action_ids)
        domain_ids = set(catalogs.all_domain_ids)
        target_ids = set(catalogs.all_target_ids)
    else:
        action_ids, domain_ids, target_ids = _collect_touched_ids(
            assessment, catalogs
        )

    return {
        "bundle_version": BUNDLE_VERSION,
        "envelope": _serialize_envelope(assessment.envelope),
        "atomic_intents": _serialize_atomics(assessment),
        "required_constraints": [
            _serialize_constraint(c)
            for c in assessment.envelope.required_constraints
        ],
        "context": _serialize_context(assessment.intent.context),
        "context_risk": (
            assessment.envelope.context_risk.model_dump()
            if assessment.envelope.context_risk is not None
            else None
        ),
        "catalogs": _build_catalog_subset(
            action_ids, domain_ids, target_ids, catalogs
        ),
        "effective_asr": _build_effective_asr_table(
            action_ids, domain_ids, catalogs
        ),
        "risk_scale": {
            "weights": dict(RISK_WEIGHTS),
            "levels": ["none", "low", "medium", "high", "critical"],
        },
        "decomposition_confidence": assessment.intent.decomposition_confidence,
    }


def _build_catalog_subset(
    action_ids: set[str],
    domain_ids: set[str],
    target_ids: set[str],
    catalogs: Catalogs,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Per-id catalog projection containing only what the Rego rules need:
    the risk profile, the category, and the label."""
    actions = {}
    for aid in sorted(action_ids):
        if not catalogs.has_action(aid):
            continue
        a = catalogs.action(aid)
        ar_dump = a.AR.model_dump()
        # ActionRisk model uses STRIDE_tags as a tuple; normalize to list
        # for JSON, and keep all enum-valued dims as plain strings.
        if "STRIDE_tags" in ar_dump:
            ar_dump["STRIDE_tags"] = list(ar_dump["STRIDE_tags"])
        actions[aid] = {
            "label": a.label,
            "category": a.category,
            "AR": ar_dump,
        }
    domains = {}
    for did in sorted(domain_ids):
        if not catalogs.has_domain(did):
            continue
        d = catalogs.domain(did)
        domains[did] = {
            "label": d.label,
            "category": d.category,
            "ASR": d.ASR.model_dump(),
        }
    targets = {}
    for tid in sorted(target_ids):
        if not catalogs.has_target(tid):
            continue
        t = catalogs.target(tid)
        targets[tid] = {
            "label": t.label,
            "category": t.category,
            "SR": t.SR.model_dump(),
        }
    return {"actions": actions, "domains": domains, "targets": targets}


def _build_effective_asr_table(
    action_ids: set[str],
    domain_ids: set[str],
    catalogs: Catalogs,
) -> dict[str, dict[str, dict[str, RiskLevel]]]:        # <- was [str, str]
    table: dict[str, dict[str, dict[str, RiskLevel]]] = {}  # <- was [str, str]
    for aid in sorted(action_ids):
        if not catalogs.has_action(aid):
            continue
        action = catalogs.action(aid)
        per_domain: dict[str, dict[str, RiskLevel]] = {}    # <- was [str, str]
        for did in sorted(domain_ids):
            if not catalogs.has_domain(did):
                continue
            domain = catalogs.domain(did)
            per_domain[did] = project_asr_as_levels(domain.ASR, action.AR)
        table[aid] = per_domain
    return table


def _serialize_envelope(envelope: RiskEnvelope) -> dict[str, Any]:
    return {
        "overall_level": envelope.overall_level,
        "overall_score": round(float(envelope.overall_score), 4),
        "per_dimension": dict(envelope.per_dimension),
        "ar_caps": dict(envelope.ar_caps),
        "asr_caps": dict(envelope.asr_caps),
        "asr_effective_caps": dict(envelope.asr_effective_caps),
        "sr_caps": dict(envelope.sr_caps),
        "stride_summary": list(envelope.stride_summary),
    }


def _serialize_atomics(
    assessment: IntentRiskAssessmentResult,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for atomic in assessment.intent.atomic_intents:
        rs = assessment.relevant_sets_by_atomic.get(atomic.id)
        out.append(
            {
                "id": atomic.id,
                "goal": atomic.goal,
                "action_id": atomic.action_id,
                "domain_id": atomic.domain_id,
                "target_id": atomic.target_id,
                "depends_on": list(atomic.depends_on),
                "rationale": atomic.rationale,
                "parameters": dict(atomic.parameters) if atomic.parameters else {},
                "relevant_actions": list(rs.action_ids) if rs else [],
                "relevant_domains": list(rs.domain_ids) if rs else [],
                "relevant_targets": list(rs.target_ids) if rs else [],
            }
        )
    return out


def _serialize_constraint(c: Constraint) -> dict[str, Any]:
    return {
        "kind": c.kind,
        "spec": dict(c.spec) if c.spec else {},
        "rationale": c.rationale,
    }


def _serialize_context(ctx: Context) -> dict[str, Any]:
    return {
        "actor": ctx.actor,
        "actor_role": ctx.actor_role,
        "environment": ctx.environment,
        "tenant_id": ctx.tenant_id,
        "time_window": ctx.time_window,
        "extra": dict(ctx.extra) if ctx.extra else {},
    }


def _build_metadata(
    assessment: IntentRiskAssessmentResult, data_json: dict[str, Any]
) -> dict[str, Any]:
    env = assessment.envelope
    return {
        "bundle_version": BUNDLE_VERSION,
        "generated_at_unix": int(time.time()),
        "framework": "intent_risk",
        "raw_request": assessment.intent.raw_request,
        "decomposition_confidence": assessment.intent.decomposition_confidence,
        "envelope_overall_level": env.overall_level,
        "envelope_overall_score": round(float(env.overall_score), 4),
        "n_atomic_intents": len(assessment.intent.atomic_intents),
        "n_required_constraints": len(env.required_constraints),
        "stride_summary": list(env.stride_summary),
        "catalog_subset_size": {
            "actions": len(data_json["catalogs"]["actions"]),
            "domains": len(data_json["catalogs"]["domains"]),
            "targets": len(data_json["catalogs"]["targets"]),
        },
        "effective_asr_pairs": sum(
            len(v) for v in data_json["effective_asr"].values()
        ),
    }
