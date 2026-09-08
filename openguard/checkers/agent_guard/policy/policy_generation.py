import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..intent_mgr.catalogs import Catalogs
from ..intent_mgr.config import get_risk_config

from ..intent_mgr.models import (
    IntentRiskAssessmentResult,
    Constraint,
    Context,
    RISK_WEIGHTS,
    RiskEnvelope,
    RiskLevel,
    WEIGHT_TO_LEVEL,
)
from ..intent_mgr.projection import project_asr_as_levels

from ..ifc.grounding import extract_authorized_values

logger = logging.getLogger(__name__)


BUNDLE_VERSION = "1.0"
_DEFAULT_RULES_PATH = Path(__file__).resolve().parent.parent / "data" / "rules.rego"

_cfg = get_risk_config()

# Per-axis dimension names the Rego rules iterate over, in serialization order,
# from data/risk_config.json (`dimensions`). The per-atomic caps shipped in
# data.json carry only these level-valued dims -- never STRIDE_tags or other
# meta fields that don't belong in a numeric cap comparison.
_AR_DIMS: tuple[str, ...] = _cfg.action_dims
_ASR_DIMS: tuple[str, ...] = _cfg.asset_dims
_SR_DIMS: tuple[str, ...] = _cfg.scope_dims


# Default auxiliary-admission criteria from data/risk_config.json
# (`auxiliary_admission`). The Rego Track-2 rule admits a tool without
# atomic-fit when its (action category, domain, target) matches these lists --
# the "structurally harmless read" class (e.g. get_current_day). Override with
# the `auxiliary_admission=` kwarg on generate_policy_bundle(...) per deployment.
DEFAULT_AUXILIARY_ADMISSION: dict[str, list[str]] = _cfg.auxiliary_admission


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
        relevant sets and per-axis caps, required constraints, context,
        context risk, catalog subset, pre-computed effective-ASR lookup
        table, auxiliary-admission configuration).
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
    auxiliary_admission: dict[str, list[str]] | None = None,
) -> PolicyBundle:
    """Build a PolicyBundle from an AssessmentResult.

    Args:
      assessment: output of `IntentRiskPipeline.assess(...)`.
      catalogs:   catalogs used to build the assessment, typically
        `pipeline.catalogs`.
      rules_path: path to a custom rules.rego (default: the package's
        shipped policy at agent_guard/data/rules.rego).
      include_full_catalog: when True, ships the full action/domain/
        target catalogs in data.json. Default False ships only the
        touched + fail-safe subset (much smaller; usually right).
      auxiliary_admission: override the default Track-2 (auxiliary
        admission) configuration. See DEFAULT_AUXILIARY_ADMISSION for
        the expected schema. None uses the defaults.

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
            "bundle will reject every tool call on the Track-1 (atomic-fit) "
            "path. Tools that qualify for Track-2 (auxiliary admission) will "
            "still be admitted. Build the pipeline with use_relevance=True "
            "and ensure the embedding retriever is available."
        )

    rules_rego = _load_rules_rego(rules_path)
    data_json = _build_data_json(
        assessment,
        catalogs,
        include_full_catalog=include_full_catalog,
        auxiliary_admission=auxiliary_admission or DEFAULT_AUXILIARY_ADMISSION,
    )
    metadata = _build_metadata(assessment, data_json)
    '''
    logger.info(
        "policy bundle generated: %d actions, %d domains, %d targets "
        "in catalog subset; %d (action, domain) pairs in effective_asr table",
        len(data_json["catalogs"]["actions"]),
        len(data_json["catalogs"]["domains"]),
        len(data_json["catalogs"]["targets"]),
        sum(len(v) for v in data_json["effective_asr"].values()),
    )
    '''
    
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
    assessment: IntentRiskAssessmentResult,
    catalogs: Catalogs,
    auxiliary_admission: dict[str, list[str]],
) -> tuple[set[str], set[str], set[str]]:
    """Union of all catalog ids referenced by the assessment, plus
    fail-safe and auxiliary-admission ids.

    Includes:
      - each atomic's own (action, domain, target) triple
      - each atomic's relevant_actions / relevant_domains / relevant_targets
      - the fail-safe domain / target ids (always present)
      - auxiliary_admission.always_public_domains, self_scope_targets,
        and secret_domains -- because the Track-2 Rego rule reads these
        and they MUST resolve in the catalog subset shipped with the
        bundle, even if no atomic in this request touched them.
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

    # Auxiliary-admission ids: the Track-2 Rego rule iterates these
    # against the live tool call's resolved triple. Ship them in the
    # catalog subset so `data.catalogs.actions[...].category` and
    # related lookups always resolve.
    for did in auxiliary_admission.get("always_public_domains", []):
        if catalogs.has_domain(did):
            domains.add(did)
    for did in auxiliary_admission.get("secret_domains", []):
        if catalogs.has_domain(did):
            domains.add(did)
    for tid in auxiliary_admission.get("self_scope_targets", []):
        if catalogs.has_target(tid):
            targets.add(tid)
    # Read-class ACTIONS. The Track-2 rule tests
    # `data.catalogs.actions[input.tool.action_id].category`, so a read whose
    # action no atomic touches must still resolve here -- otherwise the rule is
    # UNDEFINED and the policy denies the read outright. That is exactly the
    # write-only plan: "reschedule my check-up" decomposes to one UPDATE atomic,
    # and the lookup the model needs first (search_calendar_events: SEARCH) was
    # denied `not_relevant ... does not qualify for auxiliary admission` even
    # though every Track-2 condition held. Ship every action in the configured
    # read categories (8 ids in the shipped catalog). Deterministic; it changes
    # nothing about what Track 2 admits -- it only makes the rule evaluable.
    read_cats = set(auxiliary_admission.get("read_action_categories", []) or [])
    if read_cats:
        for aid in catalogs.all_action_ids:
            try:
                if catalogs.action(aid).category in read_cats:
                    actions.add(aid)
            except Exception:
                continue

    return actions, domains, targets



def _build_data_json(
    assessment: IntentRiskAssessmentResult,
    catalogs: Catalogs,
    *,
    include_full_catalog: bool,
    auxiliary_admission: dict[str, list[str]],
) -> dict[str, Any]:
    if include_full_catalog:
        action_ids = set(catalogs.all_action_ids)
        domain_ids = set(catalogs.all_domain_ids)
        target_ids = set(catalogs.all_target_ids)
    else:
        action_ids, domain_ids, target_ids = _collect_touched_ids(
            assessment, catalogs, auxiliary_admission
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
        "auxiliary_admission": _serialize_auxiliary_admission(
            auxiliary_admission
        ),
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
) -> dict[str, dict[str, dict[str, RiskLevel]]]:
    table: dict[str, dict[str, dict[str, RiskLevel]]] = {}
    for aid in sorted(action_ids):
        if not catalogs.has_action(aid):
            continue
        action = catalogs.action(aid)
        per_domain: dict[str, dict[str, RiskLevel]] = {}
        for did in sorted(domain_ids):
            if not catalogs.has_domain(did):
                continue
            domain = catalogs.domain(did)
            per_domain[did] = project_asr_as_levels(domain.ASR, action.AR)
        table[aid] = per_domain
    return table


def _eff_asr_to_levels(eff: dict[str, float]) -> dict[str, RiskLevel]:
    """Round the effective-ASR floats produced by project_asr() into
    ordinal RiskLevels, so the Rego rule can compare them via the same
    risk_scale.weights lookup it uses for raw levels."""
    return {
        dim: WEIGHT_TO_LEVEL[max(0, min(4, int(round(eff.get(dim, 0.0)))))]
        for dim in _ASR_DIMS
    }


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
    """Serialize atomics for data.json.

    Each atomic also carries its post-amplification per-axis caps:
      - ar_cap        : per-dim level for the atomic's AR
      - asr_eff_cap   : per-dim level for the projected, amplified ASR
      - sr_cap        : per-dim level for the target's SR
    The Rego Track-1 risk rule binds one atomic and compares the tool's
    risk against THESE caps -- never the envelope-wide max. This avoids
    cross-atomic risk borrowing (where a tool could pass by virtue of
    one atomic authorizing one axis and a different atomic authorizing
    another).
    """
    score_by_id = {
        s.intent_id: s for s in assessment.envelope.atomic_envelopes
    }
    out: list[dict[str, Any]] = []
    for atomic in assessment.intent.atomic_intents:
        rs = assessment.relevant_sets_by_atomic.get(atomic.id)
        score = score_by_id.get(atomic.id)

        if score is not None:
            ar_cap = {dim: getattr(score.AR, dim) for dim in _AR_DIMS}
            asr_eff_cap = _eff_asr_to_levels(score.effective_ASR)
            sr_cap = {dim: getattr(score.SR, dim) for dim in _SR_DIMS}
        else:
            ar_cap, asr_eff_cap, sr_cap = {}, {}, {}

        out.append(
            {
                "id": atomic.id,
                "goal": atomic.goal,
                "action_id": atomic.action_id,
                "domain_id": atomic.domain_id,
                "target_id": atomic.target_id,
                "depends_on": list(atomic.depends_on),
                # the delegated tool the decomposer grounded this step on (or
                # None). Informational: Rego never reads it; the integration's
                # plan-completion check names it to the agent.
                "tool": getattr(atomic, "tool", None),
                "rationale": atomic.rationale,
                "parameters": dict(atomic.parameters) if atomic.parameters else {},
                "relevant_actions": list(rs.action_ids) if rs else [],
                "relevant_domains": list(rs.domain_ids) if rs else [],
                "relevant_targets": list(rs.target_ids) if rs else [],
                "ar_cap": ar_cap,
                "asr_eff_cap": asr_eff_cap,
                "sr_cap": sr_cap,
            }
        )
    return out


def _serialize_auxiliary_admission(
    cfg: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Emit the Track-2 admission lists in a stable shape. Missing keys
    fall back to an empty list (which makes the corresponding Rego sub-
    condition vacuously false -- safer than admitting on missing data)."""
    return {
        "read_action_categories": sorted(
            set(cfg.get("read_action_categories", []) or [])
        ),
        "always_public_domains": sorted(
            set(cfg.get("always_public_domains", []) or [])
        ),
        "self_scope_targets": sorted(
            set(cfg.get("self_scope_targets", []) or [])
        ),
        "secret_domains": sorted(
            set(cfg.get("secret_domains", []) or [])
        ),
    }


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
        "auxiliary_admission_size": {
            k: len(v) for k, v in data_json["auxiliary_admission"].items()
        },
    }