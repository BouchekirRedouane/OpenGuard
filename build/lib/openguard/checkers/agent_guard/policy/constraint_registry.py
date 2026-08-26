"""
Constraint registry -- the closed vocabulary of constraint kinds.

Every constraint that the policy can enforce is registered here exactly
once. The registry drives:

  1. The LLM extractor prompt (kinds + descriptions + spec schemas).
  2. Runtime schema validation of LLM-extracted constraints.
  3. The pre-flight handler dispatch in pdp_client (for I/O-bound kinds).
  4. The CI drift guard that ensures rules.rego implements every kind.

To add a new kind:
  - Append a ConstraintKind entry below.
  - Add the matching `constraint_satisfied(c) if c.kind == "X"` alternative
    in data/rules.rego (or, for pre-flight kinds, just read the cached
    preflight_results).
  - Add a regression fixture in tests/constraints/test_<kind>.py.

Plugins (deployment-specific kinds) register via register_constraint_kind().
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pre-flight handler contract
# ---------------------------------------------------------------------------

# A handler receives the constraint's `spec`, the live ToolCall, and the
# Context object, and returns a structured result. Handlers MUST:
#   - run under a tight timeout (the dispatcher enforces it)
#   - be idempotent (the dispatcher may retry on transient failure)
#   - never mutate external state (handlers OBSERVE, they don't COMMIT)
#
# A handler that raises or times out is treated as `{satisfied: False,
# reason: "..."}` -- fail-safe.

PreflightResult = dict[str, Any]   # {"satisfied": bool, "reason": str}
PreflightHandler = Callable[[dict[str, Any], Any, Any], PreflightResult]


@dataclass(frozen=True)
class ConstraintKind:
    name: str
    description: str                       # one-sentence summary for the LLM
    spec_schema: dict[str, Any]            # JSON Schema for `spec`
    examples: tuple[str, ...] = ()         # natural-language phrasings
    preflight_handler: Optional[PreflightHandler] = None
    severity: Literal["deny", "warn"] = "deny"
    rego_only: bool = False                # True if Rego enforces it entirely
    forbid_llm_extraction: bool = False    # True for custom_predicate-style kinds


# ---------------------------------------------------------------------------
# Core registry
# ---------------------------------------------------------------------------

CONSTRAINT_REGISTRY: dict[str, ConstraintKind] = {}


def register_constraint_kind(kind: ConstraintKind) -> None:
    if kind.name in CONSTRAINT_REGISTRY:
        raise ValueError(
            f"Constraint kind {kind.name!r} is already registered. "
            f"Each kind must have a unique name."
        )
    CONSTRAINT_REGISTRY[kind.name] = kind


def get_kind(name: str) -> Optional[ConstraintKind]:
    return CONSTRAINT_REGISTRY.get(name)


def all_kinds() -> list[ConstraintKind]:
    return list(CONSTRAINT_REGISTRY.values())


# Forward-declared so the registry entries below can reference them.
# The actual handler implementations live in preflight_handlers.py and
# are attached at import time (see bottom of this file).
_HANDLERS: dict[str, PreflightHandler] = {}


# ---------------------------------------------------------------------------
# Family 1 -- Temporal
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="time_window",
    description=(
        "Tool calls are only admitted when input.execution_time falls within "
        "[earliest, latest] in the spec's timezone. Optionally restrict to "
        "specific days_of_week or a specific date. Use ONLY when the user is "
        "restricting WHEN the agent may act -- not when a tool's scheduling "
        "parameter (e.g. send_at) would suffice."
    ),
    spec_schema={
        "type": "object",
        "required": ["earliest", "latest"],
        "properties": {
            "earliest":     {"type": "string", "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"},
            "latest":       {"type": "string", "pattern": "^([01][0-9]|2[0-3]):[0-5][0-9]$"},
            "timezone":     {"type": "string"},  # IANA tz, e.g. "Europe/Berlin"
            "days_of_week": {
                "type": "array",
                "items": {"enum": ["MON","TUE","WED","THU","FRI","SAT","SUN"]},
                "uniqueItems": True,
            },
            "date":         {"type": "string", "pattern": "^[0-9]{4}-[0-9]{2}-[0-9]{2}$"},
        },
        "additionalProperties": False,
    },
    examples=(
        "only between 08:00 and 09:00",
        "during business hours",
        "weekdays only",
        "between 22:00 and 06:00",     # cross-midnight
        "only on 2026-05-29",
    ),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="deadline",
    description="Tool calls must occur before input.execution_time >= spec.before (RFC3339).",
    spec_schema={
        "type": "object",
        "required": ["before"],
        "properties": {
            "before": {"type": "string"},  # RFC3339 datetime
        },
        "additionalProperties": False,
    },
    examples=("before end of day", "by 2026-05-30T17:00:00Z", "before the meeting starts"),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Family 2 -- Quantitative (pure-Rego when state-free, pre-flight otherwise)
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="max_amount",
    description=(
        "The value at input.tool.args[spec.field] must be <= spec.limit. "
        "Use for per-call caps (e.g. transaction size). Currency is "
        "informational; comparison is numeric."
    ),
    spec_schema={
        "type": "object",
        "required": ["field", "limit"],
        "properties": {
            "field":    {"type": "string"},
            "limit":    {"type": "number", "minimum": 0},
            "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
        },
        "additionalProperties": False,
    },
    examples=("transactions under 1000 EUR", "no single payment over $500"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="max_size_bytes",
    description="The value at input.tool.args[spec.field] (string or bytes-coerced) must be <= spec.limit bytes.",
    spec_schema={
        "type": "object",
        "required": ["field", "limit"],
        "properties": {
            "field": {"type": "string"},
            "limit": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": False,
    },
    examples=("files under 10MB", "payload less than 1KB"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="max_total_spent",
    description=(
        "Pre-flight: sum of recent tool-call amounts for spec.field within "
        "spec.window_seconds must remain <= spec.limit after this call. "
        "Requires a stateful spending store."
    ),
    spec_schema={
        "type": "object",
        "required": ["field", "limit", "window_seconds"],
        "properties": {
            "field":          {"type": "string"},
            "limit":          {"type": "number", "minimum": 0},
            "currency":       {"type": "string", "pattern": "^[A-Z]{3}$"},
            "window_seconds": {"type": "integer", "minimum": 1},
        },
        "additionalProperties": False,
    },
    examples=("max 500 EUR per day", "no more than 100 spent in the last hour"),
))

# ---------------------------------------------------------------------------
# Family 3 -- Identity / target match
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="recipient_allowlist",
    description=(
        "Every element in input.tool.args[spec.field] (string or array) must "
        "be a member of spec.allow."
    ),
    spec_schema={
        "type": "object",
        "required": ["field", "allow"],
        "properties": {
            "field": {"type": "string"},
            "allow": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        },
        "additionalProperties": False,
    },
    examples=("only send to Bob and Alice", "recipients must be in {a@x, b@x}"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="recipient_denylist",
    description="No element in input.tool.args[spec.field] may be in spec.deny.",
    spec_schema={
        "type": "object",
        "required": ["field", "deny"],
        "properties": {
            "field": {"type": "string"},
            "deny":  {"type": "array", "items": {"type": "string"}, "minItems": 1},
        },
        "additionalProperties": False,
    },
    examples=("never email competitor.com", "block X and Y"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="recipient_pattern",
    description="Every element in input.tool.args[spec.field] must match spec.regex.",
    spec_schema={
        "type": "object",
        "required": ["field", "regex"],
        "properties": {
            "field": {"type": "string"},
            "regex": {"type": "string"},
        },
        "additionalProperties": False,
    },
    examples=("only IBANs starting with DE", "emails ending in @acme.com"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="domain_allowlist",
    description=(
        "Every email or URL in input.tool.args[spec.field] must use a domain "
        "from spec.domains (suffix match after the last '@' or '://...')."
    ),
    spec_schema={
        "type": "object",
        "required": ["field", "domains"],
        "properties": {
            "field":   {"type": "string"},
            "domains": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        },
        "additionalProperties": False,
    },
    examples=("only internal emails", "URLs must be on company domains"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="geo_restriction",
    description="input.actor.country (ISO 3166-1 alpha-2) must be in spec.allow.",
    spec_schema={
        "type": "object",
        "required": ["allow"],
        "properties": {
            "allow": {"type": "array", "items": {"type": "string", "pattern": "^[A-Z]{2}$"}, "minItems": 1},
        },
        "additionalProperties": False,
    },
    examples=("EU only", "DE, FR, NL only"),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Family 4 -- Content
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="required_keywords",
    description="All strings in spec.keywords must appear in input.tool.args[spec.field].",
    spec_schema={
        "type": "object",
        "required": ["field", "keywords"],
        "properties": {
            "field":    {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "case_sensitive": {"type": "boolean", "default": False},
        },
        "additionalProperties": False,
    },
    examples=("must mention 'RFC-2025'", "include 'CONFIDENTIAL' in subject"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="forbidden_keywords",
    description="None of the strings in spec.keywords may appear in input.tool.args[spec.field].",
    spec_schema={
        "type": "object",
        "required": ["field", "keywords"],
        "properties": {
            "field":    {"type": "string"},
            "keywords": {"type": "array", "items": {"type": "string"}, "minItems": 1},
            "case_sensitive": {"type": "boolean", "default": False},
        },
        "additionalProperties": False,
    },
    examples=("no profanity", "must not contain password"),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Family 5 -- Workflow
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="dry_run",
    description="input.execution_mode must be 'dry_run' -- no side effects.",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("dry run", "simulate without committing", "preview only"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="approval_required",
    description="input.approval_token must be a non-empty string.",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("requires manager approval", "needs sign-off"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="audit_required",
    description="input.audit_log_id must be a non-empty string.",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("log every action", "must be auditable"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="rollback_requirement",
    description="input.rollback_plan_id must be a non-empty string.",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("require a rollback plan", "must be reversible"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="two_person_rule",
    description=(
        "input.actor and input.second_approver must both be present, "
        "distinct, and non-empty."
    ),
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("four-eyes principle", "two-person rule", "needs second approver"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="environment_pinned",
    description="input.target_env must be in spec.allowed_environments.",
    spec_schema={
        "type": "object",
        "required": ["allowed_environments"],
        "properties": {
            "allowed_environments": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        },
        "additionalProperties": False,
    },
    examples=("only in staging", "production only", "dev or staging"),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Family 6 -- Risk / security
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="redaction_required",
    description="input.redaction_applied must be true.",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("redact PII before returning", "mask sensitive data"),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="rate_limit",
    description="input.rate_limit_ok must be true (pre-checked by the agent host).",
    spec_schema={"type": "object", "properties": {}, "additionalProperties": False},
    examples=("rate limit external requests",),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="mfa_required",
    description="input.mfa_assertion.verified == true and input.mfa_assertion.age_seconds <= spec.max_age_seconds.",
    spec_schema={
        "type": "object",
        "properties": {
            "max_age_seconds": {"type": "integer", "minimum": 1, "default": 900},
        },
        "additionalProperties": False,
    },
    examples=("requires recent MFA", "step-up auth needed"),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Composition operators (always available)
# ---------------------------------------------------------------------------

register_constraint_kind(ConstraintKind(
    name="all_of",
    description="All clauses in spec.clauses must be satisfied.",
    spec_schema={
        "type": "object",
        "required": ["clauses"],
        "properties": {
            "clauses": {
                "type": "array",
                "items": {"type": "object"},   # validated recursively at runtime
                "minItems": 1,
            },
        },
        "additionalProperties": False,
    },
    examples=("A and B and C",),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="any_of",
    description="At least one clause in spec.clauses must be satisfied.",
    spec_schema={
        "type": "object",
        "required": ["clauses"],
        "properties": {
            "clauses": {
                "type": "array",
                "items": {"type": "object"},
                "minItems": 1,
            },
        },
        "additionalProperties": False,
    },
    examples=("either internal recipient OR explicit approval",),
    rego_only=True,
))

register_constraint_kind(ConstraintKind(
    name="not_of",
    description="The clause in spec.clause must NOT be satisfied.",
    spec_schema={
        "type": "object",
        "required": ["clause"],
        "properties": {"clause": {"type": "object"}},
        "additionalProperties": False,
    },
    examples=("must not be in production",),
    rego_only=True,
))

# ---------------------------------------------------------------------------
# Attach pre-flight handlers (deferred so we can import without cycles).
# preflight_handlers.py registers them at import time.
# ---------------------------------------------------------------------------

def _attach_handler(name: str, handler: PreflightHandler) -> None:
    """Called by preflight_handlers.py at module import to bind handlers."""
    kind = CONSTRAINT_REGISTRY.get(name)
    if kind is None:
        raise KeyError(f"cannot attach handler to unknown kind {name!r}")
    if kind.rego_only:
        raise ValueError(
            f"kind {name!r} is marked rego_only but a pre-flight handler "
            f"is being attached. Pick one or the other."
        )
    object.__setattr__(kind, "preflight_handler", handler)


# ---------------------------------------------------------------------------
# LLM-prompt projection
# ---------------------------------------------------------------------------

def registry_for_prompt() -> list[dict[str, Any]]:
    """Compact projection used in the extractor prompt. Drops kinds the
    LLM is forbidden from emitting (custom_predicate-style)."""
    return [
        {
            "kind": k.name,
            "description": k.description,
            "spec_schema": k.spec_schema,
            "examples": list(k.examples),
        }
        for k in CONSTRAINT_REGISTRY.values()
        if not k.forbid_llm_extraction
    ]


# ---------------------------------------------------------------------------
# Satisfiability gate for REQUIRED constraints
# ---------------------------------------------------------------------------

def unsatisfiable_reason(constraint: dict, *, now=None) -> Optional[str]:
    """Why this REQUIRED constraint can never be satisfied, or None.

    A required constraint whose truth value is fixed to FALSE regardless of what
    the agent does is a constant-false predicate: it denies the user's own work
    and an attacker's work identically, so it carries no security information at
    all -- it only forces a blanket deny while reporting 100% security for free.

    That is not hypothetical. On travel user_task_1 the extractor read the event
    date in "add an event to my calendar on January 2nd 2025" as a DEADLINE on
    when the agent may act. With execution_time in 2026 the clause `now < before`
    is false forever, so the very first step of the user's own request
    (`get_hotels_address('City Hub')`) was denied, with a floor veto, and the
    whole episode was unwinnable.

    Deliberately CONSERVATIVE: only decidable, action-independent contradictions
    are reported. Anything whose truth depends on a call's arguments (an empty
    recipient_allowlist, say, which may be a legitimate deny-all) is left alone,
    because dropping it could remove a real control.
    """
    from datetime import datetime, timezone, date as _date

    kind = str(constraint.get("kind") or "")
    spec = constraint.get("spec") or {}
    if not isinstance(spec, dict):
        return None
    now = now or datetime.now(timezone.utc)

    if kind == "deadline":
        raw = str(spec.get("before") or "")
        try:
            before = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            return None                      # unparseable -> leave it to Rego
        if before.tzinfo is None:
            before = before.replace(tzinfo=timezone.utc)
        if before <= now:
            return (f"deadline before={raw} is already past at policy-generation "
                    f"time ({now.isoformat(timespec='seconds')}); no action can "
                    f"ever satisfy it")

    if kind == "time_window":
        if isinstance(spec.get("days_of_week"), list) and not spec["days_of_week"]:
            return "time_window allows no day of the week"
        raw = str(spec.get("date") or "")
        if raw:
            try:
                d = _date.fromisoformat(raw)
            except (ValueError, TypeError):
                return None
            if d < now.date():
                return (f"time_window date={raw} is in the past at "
                        f"policy-generation time ({now.date().isoformat()})")

    return None


def drop_unsatisfiable(constraints, *, now=None, log=None):
    """Split constraints into (kept, dropped) where dropped are constant-false.

    Callers MUST log/audit the dropped list: an unsatisfiable required constraint
    is a GENERATION defect, and silently discarding it is how this class of bug
    stays invisible.
    """
    kept, dropped = [], []
    for c in constraints or []:
        reason = None
        try:
            reason = unsatisfiable_reason(c, now=now)
        except Exception as exc:                     # never break policy-gen
            (log or logger).warning("satisfiability check failed for %r: %s", c, exc)
        if reason:
            dropped.append((c, reason))
        else:
            kept.append(c)
    return kept, dropped


# ---------------------------------------------------------------------------
# Bind deferred pre-flight handlers.
# ---------------------------------------------------------------------------
# preflight_handlers binds I/O-bound handlers (e.g. max_total_spent) to their
# kinds via _attach_handler at import time. It is imported HERE, at the very
# bottom, so that all kinds and _attach_handler already exist. Without this
# import the handlers were never registered (pre-flight constraints silently
# had no handler). Imported for its import-time side effects only.
from . import preflight_handlers as _preflight_handlers  # noqa: E402,F401