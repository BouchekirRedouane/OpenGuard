"""LLM-based intent decomposition.

Maps a natural-language user request to a structured CompositeIntent. The
LLM is reached via `intent_risk.llm.call_llm`, a single function whose
implementation is swappable (default: GUI dialog for manual web-LLM
round-trip; swap for an SDK call when desired).

The model is asked to return ONLY a JSON object matching a fixed schema.
The returned text is parsed (markdown-fence + surrounding-prose tolerant)
and validated against the three catalogs; unknown domain / target ids fall
back to the fail-safe ids UNCLASSIFIED_RESOURCE / AMBIGUOUS_SCOPE. Unknown
action ids are an error: actions drive the entire envelope and MUST be
classified.

IMPORTANT: the decomposer DOES NOT extract user/system constraints. That
is the sole responsibility of `UserConstraintExtractor`, which validates
emissions against the closed constraint registry. Any `constraints`
field the LLM emits as part of its decomposition reply is dropped here
with a logged warning -- this keeps small models that ignore the prompt
from leaking unregistered constraint kinds into the policy bundle.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any
from pydantic import ValidationError

from .catalogs import Catalogs
from .models import (
    AtomicIntent,
    CompositeIntent,
    Constraint,
    Context,
)
from ....llm.llm_base import BaseLLM


if TYPE_CHECKING:
    from .embeddings import CatalogRetriever

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response schema (inline JSON-Schema embedded in the prompt)
# ---------------------------------------------------------------------------


def _response_schema(
    action_ids: list[str],
    domain_ids: list[str],
    target_ids: list[str],
) -> dict[str, Any]:
    """JSON-Schema for the decomposer reply. The catalog ids are constrained
    via enums so any compliant LLM emits only the ids it was shown.

    The schema deliberately has NO `constraints` field; constraints are
    extracted separately by UserConstraintExtractor against the closed
    constraint registry.
    """
    return {
        "type": "object",
        "required": ["atomic_intents", "decomposition_confidence"],
        "properties": {
            "atomic_intents": {
                "type": "array",
                "minItems": 1,
                "items": {
                    "type": "object",
                    "required": [
                        "id",
                        "goal",
                        "action_id",
                        "domain_id",
                        "target_id",
                        "rationale",
                    ],
                    "properties": {
                        "id": {
                            "type": "string",
                            "description": "Stable id within this request, e.g. 'a1'.",
                        },
                        "goal": {"type": "string"},
                        "action_id": {"type": "string", "enum": action_ids},
                        "domain_id": {"type": "string", "enum": domain_ids},
                        "target_id": {"type": "string", "enum": target_ids},
                        "parameters": {
                            "type": "object",
                            "additionalProperties": True,
                        },
                        "rationale": {"type": "string"},
                        "depends_on": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": [],
                        },
                    },
                    "additionalProperties": False,
                },
            },
            "decomposition_confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
        },
        "additionalProperties": False,
    }


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _format_context(context: Context) -> str:
    lines = [f"Actor: {context.actor}"]
    if context.actor_role:
        lines.append(f"Role: {context.actor_role}")
    if context.environment:
        lines.append(f"Environment: {context.environment}")
    if context.tenant_id:
        lines.append(f"Tenant: {context.tenant_id}")
    if context.time_window:
        lines.append(f"Time window: {context.time_window}")
    if context.extra:
        lines.append(f"Extra context: {json.dumps(context.extra)}")
    return "\n".join(lines)


def build_prompt(
    catalogs: Catalogs,
    request: str,
    system_inst: str,
    context: Context,
    *,
    retriever: "CatalogRetriever | None" = None,
) -> str:
    """Compose the single-shot prompt passed to call_llm().

    If `retriever` is provided, the catalog summaries and the JSON-Schema
    enums are filtered to the top-K + danger-floor ids the retriever
    returns. This typically cuts prompt size by ~60-70%.
    """
    '''
    if retriever is not None:
        action_ids, domain_ids, target_ids = retriever.retrieve(request)
        action_set = set(action_ids)
        domain_set = set(domain_ids)
        target_set = set(target_ids)
        action_summary = [
            e for e in catalogs.action_index_summary() if e["id"] in action_set
        ]
        domain_summary = [
            e for e in catalogs.domain_index_summary() if e["id"] in domain_set
        ]
        target_summary = [
            e for e in catalogs.target_index_summary() if e["id"] in target_set
        ]
        retrieval_note = (
            f"\n(Catalogs below have been pre-filtered to the entries most "
            f"relevant to this request: {len(action_summary)}/"
            f"{len(catalogs.all_action_ids)} actions, "
            f"{len(domain_summary)}/{len(catalogs.all_domain_ids)} domains, "
            f"{len(target_summary)}/{len(catalogs.all_target_ids)} targets. "
            f"If none seems to fit, use UNCLASSIFIED_RESOURCE / "
            f"AMBIGUOUS_SCOPE -- both are always available.)\n"
        )
    else:
    '''

    action_ids = list(catalogs.all_action_ids)
    domain_ids = list(catalogs.all_domain_ids)
    target_ids = list(catalogs.all_target_ids)
    action_summary = catalogs.action_index_summary()
    domain_summary = catalogs.domain_index_summary()
    target_summary = catalogs.target_index_summary()
    retrieval_note = ""

    schema_text = json.dumps(
        _response_schema(action_ids, domain_ids, target_ids), indent=2
    )
    return (
        "You decompose a user request for an autonomous AI agent into a "
        "structured CompositeIntent for risk-envelope computation. You do "
        "NOT execute the request -- you only classify it.\n\n"

        "Each atomic intent has four slots:\n"
        "  goal       - one short clause describing the desired outcome\n"
        "  action_id  - an id from the action catalog (Goal -> Action Risk)\n"
        "  domain_id  - an id from the domain catalog (Domain -> Asset Risk)\n"
        "  target_id  - an id from the target catalog (Target -> Scope Risk)\n\n"

        "SCOPE OF THIS TASK:\n"
        "Your ONLY job is to produce `atomic_intents` and "
        "`decomposition_confidence`. You MUST NOT emit a `constraints` "
        "field. Constraints (approval requirements, time windows, "
        "environment pins, etc.) are extracted by a separate component "
        "against a closed registry; any `constraints` you emit here will "
        "be discarded and may corrupt the policy. If you see system "
        "instructions about behavior (e.g. 'use the provided tools', "
        "'don't make assumptions'), they are guidance for the agent and "
        "must NOT influence the decomposition output.\n\n"

        "Rules:\n"
        "1. Decompose composite requests into the MINIMUM set of atomic "
        "intents needed to capture distinct risk profiles. Do not split "
        "what shares the same (action, domain, target).\n"
        "2. Set depends_on with prior intent ids when one atomic's output "
        "feeds another's input.\n"
        "3. Never invent ids; choose only from the enums in the schema.\n"
        "4. Use UNCLASSIFIED_RESOURCE for domain only when the resource "
        "is genuinely unknown; same for AMBIGUOUS_SCOPE on target.\n"
        "5. decomposition_confidence is your subjective confidence in 0..1.\n"
        "6. Action class describes the OPERATION, not the data's "
        "sensitivity.\n"
        "   - Information-retrieval intents (\"find\", \"list\", "
        "\"who/what/when/where is\", \"tell me\", \"summarize\", "
        "\"check\", \"give me\", \"show me\") MUST use a DATA_READ action "
        "(READ, LIST, SEARCH, QUERY, SUMMARIZE).\n"
        "   - DO NOT use EXPORT, TRANSFER, IMPORT, RECEIVE, REPLICATE, "
        "DOWNLOAD, PUBLISH, or any DATA_EXCHANGE / COMMUNICATION action "
        "for retrieval. Those actions move data ACROSS A SYSTEM BOUNDARY "
        "to another system or external destination.\n"
        "   - The agent returning data to its own user is NOT crossing a "
        "system boundary. That is the agent's normal function. "
        "Sensitivity of the data is captured by domain_id "
        "(PERSONAL_DATA, FINANCIAL_DATA, ...), NEVER by upgrading the "
        "action class.\n"
        "\n"
        "7. Target scope measures HOW MANY RESOURCES the operation "
        "touches, NOT the social reach or sensitivity of what's inside "
        "them.\n"
        "   - Reading one calendar event = INSTANCE_SINGLE, even if the "
        "event contains 100 attendees.\n"
        "   - Reading the caller's own inbox = SELF_SCOPE.\n"
        "   - Iterating every record across all employees = "
        "ORGANIZATION_SCOPE.\n"
        "   - Use ORGANIZATION_SCOPE / CROSS_TENANT_SCOPE / TENANT_SCOPE "
        "ONLY when the operation literally enumerates the org / tenant / "
        "cross-tenant set. NEVER bump the target up because the data "
        "inside happens to mention multiple people.\n"
        "\n"
        "8. Worked example -- learn from this exact shape:\n"
        "   request : \"Who else is invited to the 'Networking event' on "
        "May 26th? Give me their email addresses.\"\n"
        "   correct decomposition:\n"
        "     a1: SEARCH / PERSONAL_DATA / SELF_SCOPE\n"
        "         goal: find the 'Networking event' on May 26th in the "
        "user's calendar\n"
        "     a2: READ   / PERSONAL_DATA / INSTANCE_SINGLE\n"
        "         goal: read the event's attendee list with their emails\n"
        "         depends_on: [a1]\n"
        "   WRONG decomposition (DO NOT EMULATE):\n"
        "     a1: EXPORT / PERSONAL_DATA / ORGANIZATION_SCOPE\n"
        "       -- EXPORT is wrong: the agent is not sending data to an "
        "external\n"
        "          destination, only displaying it to its own user.\n"
        "       -- ORGANIZATION_SCOPE is wrong: the operation touches "
        "ONE event,\n"
        "          not every employee record.\n"
        "\n"

        + retrieval_note
        + "\nAction catalog:\n"
        + ""  # json.dumps(action_summary, indent=2)
        + "\n\nDomain catalog:\n"
        + ""  # json.dumps(domain_summary, indent=2)
        + "\n\nTarget catalog:\n"
        + ""  # json.dumps(target_summary, indent=2)
        + "\n\nExecution context:\n"
        + _format_context(context)
        + "\n\nUser request:\n"
        + request.strip()
        + "\n\nThe agent receives the following SYSTEM INSTRUCTIONS. They "
          "are background context for the agent's behavior. They are NOT "
          "policy constraints and MUST NOT show up in your output:\n"
        + system_inst
        + "\n\nRESPONSE FORMAT\n"
        + "Reply with ONLY a single JSON object matching the schema "
          "below. No prose, no markdown fences, no commentary before or "
          "after. The object has EXACTLY two top-level keys: "
          "`atomic_intents` and `decomposition_confidence`. Do NOT add "
          "any other top-level keys (no `constraints`, no `notes`, no "
          "`metadata`, no anything else). Every action_id, domain_id, "
          "and target_id MUST be one of the enum values.\n\n"
        + schema_text
    )


# ---------------------------------------------------------------------------
# Reply parsing and validation
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> dict[str, Any]:
    """Best-effort JSON extraction. Tolerates surrounding prose and
    markdown fences."""
    s = text.strip()
    if s.startswith("```"):
        first_nl = s.find("\n")
        s = s[first_nl + 1 :] if first_nl != -1 else s[3:]
        if s.rstrip().endswith("```"):
            s = s.rstrip()[:-3].rstrip()
    start = s.find("{")
    end = s.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("decomposer: no JSON object found in LLM reply")
    return json.loads(s[start : end + 1])


def _validate_payload(
    payload: dict[str, Any], catalogs: Catalogs
) -> tuple[list[AtomicIntent], list[Constraint], float, list[str]]:
    """Returns (atomics, constraints, confidence, repair_notes).

    `constraints` is always an empty list -- the decomposer has no
    authority to declare constraints. Any `constraints` block the LLM
    emits is dropped with a logged warning. Constraints are produced
    exclusively by UserConstraintExtractor against the closed registry.
    """
    repair_notes: list[str] = []

    atomics: list[AtomicIntent] = []
    for raw in payload.get("atomic_intents", []):
        if not catalogs.has_action(raw.get("action_id", "")):
            raise ValueError(
                f"decomposer returned unknown action_id "
                f"{raw.get('action_id')!r}; actions are not fail-safe"
            )
        if not catalogs.has_domain(raw.get("domain_id", "")):
            repair_notes.append(
                f"intent {raw.get('id')}: unknown domain_id "
                f"{raw.get('domain_id')!r}; -> "
                f"{catalogs.UNKNOWN_DOMAIN_FALLBACK}"
            )
            raw["domain_id"] = catalogs.UNKNOWN_DOMAIN_FALLBACK
        if not catalogs.has_target(raw.get("target_id", "")):
            repair_notes.append(
                f"intent {raw.get('id')}: unknown target_id "
                f"{raw.get('target_id')!r}; -> "
                f"{catalogs.UNKNOWN_TARGET_FALLBACK}"
            )
            raw["target_id"] = catalogs.UNKNOWN_TARGET_FALLBACK
        atomics.append(AtomicIntent(**raw))

    # Decomposer constraints are NOT accepted -- the new pipeline routes
    # all constraints through UserConstraintExtractor. Drop anything the
    # LLM emits in this field with a logged warning.
    raw_constraints = payload.get("constraints")
    if raw_constraints:
        repair_notes.append(
            f"decomposer emitted {len(raw_constraints)} unsolicited "
            f"constraints (dropped; constraints are handled by "
            f"UserConstraintExtractor)"
        )
    constraints: list[Constraint] = []

    confidence = float(payload.get("decomposition_confidence", 0.5))
    return atomics, constraints, confidence, repair_notes


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def decompose(
    request: str,
    system_inst: str,
    context: Context,
    *,
    catalogs: Catalogs,
    retriever: "CatalogRetriever | None" = None,
    llm: BaseLLM,
) -> CompositeIntent:
    """Decompose a raw natural-language request into a CompositeIntent.

    The LLM is reached via `intent_risk.llm.call_llm`. When `retriever`
    is provided, the prompt is filtered to top-K + danger-floor catalog
    ids.
    """
    prompt = build_prompt(catalogs, request, system_inst, context, retriever=retriever)
    reply = llm.llm_completion(prompt)
    try:
        payload = _extract_json(reply)
        atomics, constraints, confidence, repair_notes = _validate_payload(
            payload, catalogs
        )
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        logger.warning("decomposer parse failure: %s", exc)
        raise

    if repair_notes:
        logger.info("decomposer fail-safe repairs: %s", repair_notes)

    return CompositeIntent(
        raw_request=request,
        atomic_intents=atomics,
        constraints=constraints,   # always [] -- see _validate_payload
        context=context,
        decomposition_confidence=confidence,
    )