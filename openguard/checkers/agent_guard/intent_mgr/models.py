"""
Strict typed data models for the intent-risk pipeline.

Two orthogonal layers:
  - Catalog-shaped models (ActionRisk, AssetRisk, ScopeRisk) mirror the JSON
    catalogs and use the shared 5-level ordinal scale.
  - Runtime models (Atomic/CompositeIntent, AtomicRiskScore, RiskEnvelope)
    flow through the pipeline.

All models are frozen where it makes sense, and risk vectors are validated
against the canonical level set.
"""
from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import get_risk_config


# The ordinal risk vocabulary is a STATIC type (pydantic validates catalog
# fields against it), so it stays here -- but the numeric weights, STRIDE
# tags and the user-facing breakdown keys are loaded from data/risk_config.json
# so they can be retuned without editing code. The loader is validated to keep
# these in lock-step (see the assertions at the bottom of this module).
RiskLevel = Literal["none", "low", "medium", "high", "critical"]

_CFG = get_risk_config()

RISK_WEIGHTS: dict[str, int] = _CFG.risk_weights
WEIGHT_TO_LEVEL: dict[int, RiskLevel] = _CFG.weight_to_level  # type: ignore[assignment]

STRIDE_TAGS = _CFG.stride_tags


def level_max(*levels: RiskLevel) -> RiskLevel:
    return WEIGHT_TO_LEVEL[max(RISK_WEIGHTS[lvl] for lvl in levels)]


def level_clamp(weight: int) -> RiskLevel:
    return WEIGHT_TO_LEVEL[max(0, min(4, weight))]


# ---------------------------------------------------------------------------
# Catalog-shaped risk profiles
# ---------------------------------------------------------------------------

class ActionRisk(BaseModel):
    """AR profile attached to an Action in action_catalog.json."""

    model_config = ConfigDict(frozen=True)

    Reversibility: RiskLevel
    Mutation: RiskLevel
    Propagation: RiskLevel
    PrivilegeSurface: RiskLevel
    STRIDE_tags: tuple[str, ...] = Field(default_factory=tuple)

    @field_validator("STRIDE_tags", mode="before")
    @classmethod
    def _coerce_tags(cls, v: Any) -> tuple[str, ...]:
        if v is None:
            return tuple()
        return tuple(v)

    def vector(self) -> dict[str, int]:
        return {
            "Reversibility": RISK_WEIGHTS[self.Reversibility],
            "Mutation": RISK_WEIGHTS[self.Mutation],
            "Propagation": RISK_WEIGHTS[self.Propagation],
            "PrivilegeSurface": RISK_WEIGHTS[self.PrivilegeSurface],
        }

    def max_weight(self) -> int:
        return max(self.vector().values())


class AssetRisk(BaseModel):
    """ASR profile attached to a Domain in domain_catalog.json."""

    model_config = ConfigDict(frozen=True)

    ConfidentialityImpact: RiskLevel
    IntegrityImpact: RiskLevel
    AvailabilityImpact: RiskLevel
    PrivilegeCriticality: RiskLevel
    TrustBoundarySensitivity: RiskLevel
    RegulatorySensitivity: RiskLevel
    Recoverability: RiskLevel
    SystemicDependency: RiskLevel

    def vector(self) -> dict[str, int]:
        return {k: RISK_WEIGHTS[getattr(self, k)] for k in self.model_fields}

    def max_weight(self) -> int:
        return max(self.vector().values())


class ScopeRisk(BaseModel):
    """SR profile attached to a Target in target_catalog.json."""

    model_config = ConfigDict(frozen=True)

    Cardinality: RiskLevel
    Breadth: RiskLevel
    Ambiguity: RiskLevel
    CrossBoundaryEffect: RiskLevel

    def vector(self) -> dict[str, int]:
        return {k: RISK_WEIGHTS[getattr(self, k)] for k in self.model_fields}

    def max_weight(self) -> int:
        return max(self.vector().values())












# ---------------------------------------------------------------------------
# Intent representation
# ---------------------------------------------------------------------------


class Constraint(BaseModel):
    """A constraint attached to a CompositeIntent or AtomicIntent.

    `kind` is a controlled vocabulary in policy land
    (e.g. 'approval_required', 'rate_limit', 'redaction_required',
    'environment_pinned', 'time_window', 'audit_required').
    `spec` carries kind-specific parameters.
    """

    model_config = ConfigDict(frozen=True)

    kind: str
    spec: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""


class Context(BaseModel):
    """Execution context for the request."""

    actor: str
    actor_role: str | None = None
    environment: str | None = None  # 'dev' | 'staging' | 'prod' | ...
    tenant_id: str | None = None
    time_window: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class AtomicIntent(BaseModel):
    """A single atomic intent after decomposition.

    The ids must resolve into the three catalogs; if a decomposition cannot
    confidently resolve a slot, it falls back to the fail-safe ids
    (UNCLASSIFIED_RESOURCE for domain, AMBIGUOUS_SCOPE for target).
    """

    id: str  # stable id within a CompositeIntent, e.g. 'a1', 'a2'
    goal: str  # natural-language goal phrase
    action_id: str
    domain_id: str
    target_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    depends_on: tuple[str, ...] = Field(default_factory=tuple)
    # REGISTRY GROUNDING. `tool` is the one DELEGATED tool the decomposer says
    # performs this step (validated against the closed delegated set, else
    # None). The three `tool_*` ids are that tool's registry labels, copied at
    # validation time -- action, domain, and the target only when the registry
    # declares it `fixed` (an argument-derived target is never pre-granted).
    # They are unioned into the atomic's relevant sets so a step that names a
    # tool cannot be denied as `not_relevant` merely because the LLM chose a
    # valid-but-different catalog id than the registry uses for that tool.
    # SECURITY: inputs are the signed request and the operator's registry;
    # nothing from a tool output reaches decomposition, so an injection cannot
    # name a tool here, and the union is bounded to one registry triple of one
    # already-delegated tool. Every floor still runs on the resolved triple.
    tool: str | None = None
    tool_action_id: str | None = None
    tool_domain_id: str | None = None
    tool_target_id: str | None = None


class CompositeIntent(BaseModel):
    """A user request decomposed into one or more atomic intents."""

    raw_request: str
    atomic_intents: list[AtomicIntent]
    constraints: list[Constraint] = Field(default_factory=list)
    context: Context
    decomposition_confidence: float = 1.0  # 0..1


# ---------------------------------------------------------------------------
# Risk scoring and envelope
# ---------------------------------------------------------------------------


class ContextRisk(BaseModel):
    """Context Risk -- actor identity, role fit, session strength, and
    environmental anomalies for the request.

    All dimensions are monotonic (higher = more risk), same polarity as
    AR / ASR / SR / Recoverability. Inverse-polarity dimensions from the
    framework spec are stored under inverted names so the scale stays
    unambiguous:
      IdentityAssurance  -> IdentityWeakness     (high = unverified actor)
      RoleAlignment      -> RoleMisalignment     (high = role doesn't fit)
      SessionAssurance   -> SessionWeakness      (high = weak session)

    AuthorizationStatus is categorical, not numeric -- per the framework,
    authorization is a hard decision, not a risk score.
    """

    model_config = ConfigDict(frozen=True)

    IdentityWeakness: RiskLevel
    RoleMisalignment: RiskLevel
    SessionWeakness: RiskLevel
    EnvironmentalAnomaly: RiskLevel
    AuthorizationStatus: Literal["allowed", "unknown", "denied"]

    def vector(self) -> dict[str, int]:
        return {
            "IdentityWeakness": RISK_WEIGHTS[self.IdentityWeakness],
            "RoleMisalignment": RISK_WEIGHTS[self.RoleMisalignment],
            "SessionWeakness": RISK_WEIGHTS[self.SessionWeakness],
            "EnvironmentalAnomaly": RISK_WEIGHTS[self.EnvironmentalAnomaly],
        }

    def max_weight(self) -> int:
        return max(self.vector().values())


class AtomicRiskScore(BaseModel):
    """Per-atomic-intent risk profile.

    Stores the raw catalog-derived (AR, ASR, SR) profiles, the
    action-projected effective ASR (post-mask), the post-amplification
    profiles produced by compound-risk analysis, and the composite score.
    """

    intent_id: str
    action_id: str
    domain_id: str
    target_id: str

    AR: ActionRisk
    ASR: AssetRisk
    SR: ScopeRisk

    # Effective ASR after action-mask projection. Keys are the 8 ASR
    # dimensions; values are floats in [0, 4] (same scale as RISK_WEIGHTS).
    effective_ASR: dict[str, float] = Field(default_factory=dict)

    composite_score: float  # 0..4
    composite_level: RiskLevel
    stride: tuple[str, ...] = Field(default_factory=tuple)
    rationale: str = ""

    amplification_notes: tuple[str, ...] = Field(default_factory=tuple)


# User-facing dimensions of the per-dimension envelope (from risk_config.json).
PER_DIMENSION_KEYS: tuple[str, ...] = _CFG.envelope_breakdown


class RiskEnvelope(BaseModel):
    """The Intent Risk Envelope -- the deliverable of the pipeline.

    Describes (it does not enforce) the maximum risk the user implicitly
    authorized via their request, broken down per axis and per atomic
    intent. Downstream agent runtimes consume this to make their own
    tool / data / approval decisions; those decisions are out of scope here.
    """

    overall_level: RiskLevel
    overall_score: float

    # User-facing per-dimension summary across all atomics.
    # Keys are PER_DIMENSION_KEYS (Confidentiality / Integrity / ...).
    per_dimension: dict[str, RiskLevel] = Field(default_factory=dict)

    # Per-axis caps (dimension-wise max across atomics).
    # asr_caps holds the RAW asset risk; asr_effective_caps holds the
    # action-projected risk per atomic -- usually the right thing to read.
    ar_caps: dict[str, RiskLevel]
    asr_caps: dict[str, RiskLevel]
    asr_effective_caps: dict[str, RiskLevel] = Field(default_factory=dict)
    sr_caps: dict[str, RiskLevel]

    # Context risk -- informational; does not modulate overall_score.
    context_risk: ContextRisk | None = None

    # Required policy constraints (the agent runtime MUST enforce these).
    required_constraints: tuple[Constraint, ...] = Field(default_factory=tuple)

    # Per-atomic detail used for audit and explanation.
    atomic_envelopes: tuple[AtomicRiskScore, ...]

    # Aggregate STRIDE flags across all atomic intents.
    stride_summary: tuple[str, ...] = Field(default_factory=tuple)

    rationale: str = ""


class RelevantSets(BaseModel):
    """Pre-computed semantic neighborhoods for one atomic intent.

    For each slot (action / domain / target), holds the ids the tool's
    triple may match against. The atomic's own id is always the first
    entry; the remainder is the top-K nearest catalog ids by cached
    embedding similarity.

    Used by `intent_risk.relevance.check_tool_relevance` as set membership
    tests (no math at evaluation time).
    """

    model_config = ConfigDict(frozen=True)

    atomic_id: str
    action_ids: tuple[str, ...]
    domain_ids: tuple[str, ...]
    target_ids: tuple[str, ...]

    def matches(self, action_id: str, domain_id: str, target_id: str) -> bool:
        return (
            action_id in self.action_ids
            and domain_id in self.domain_ids
            and target_id in self.target_ids
        )


class IntentRiskAssessmentResult(BaseModel):
    """The pipeline's full output: decomposed intent + risk envelope.

    `relevant_sets_by_atomic` is populated when the pipeline is built with
    `use_relevance=True` (the default) and the embedding retriever is
    available. The mapping is `{atomic.id: RelevantSets}`. It is meant to
    be shipped alongside the envelope -- e.g. into the future Rego
    data.json bundle.
    """

    intent: CompositeIntent
    envelope: RiskEnvelope
    relevant_sets_by_atomic: dict[str, RelevantSets] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Config <-> schema lock-step validation
# ---------------------------------------------------------------------------
# Guarantees risk_config.json cannot drift from the typed schema these models
# enforce. Runs at import time; a mismatch fails fast with a clear message
# rather than producing silently wrong risk scores.

def _validate_config_against_schema() -> None:
    cfg_levels = _CFG.levels
    literal_levels = get_args(RiskLevel)
    if cfg_levels != literal_levels:
        raise ValueError(
            "risk_config.json risk_scale.levels "
            f"{list(cfg_levels)} != models.RiskLevel {list(literal_levels)}; "
            "changing the level vocabulary requires editing both."
        )

    expected = {
        "action_risk": (set(_CFG.action_dims), set(ActionRisk.model_fields) - {"STRIDE_tags"}),
        "asset_risk": (set(_CFG.asset_dims), set(AssetRisk.model_fields)),
        "scope_risk": (set(_CFG.scope_dims), set(ScopeRisk.model_fields)),
    }
    for axis, (cfg_dims, model_dims) in expected.items():
        if cfg_dims != model_dims:
            raise ValueError(
                f"risk_config.json dimensions.{axis} {sorted(cfg_dims)} does not "
                f"match the {axis} model fields {sorted(model_dims)}."
            )


_validate_config_against_schema()
