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

from ..utils import show_spinner

from ..tool_mgr.tool_descriptor import ToolRegistry
from ..tool_mgr.user_tool_registry import UserToolRegistry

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


def _clip(s: str, n: int = 88) -> str:
    """First sentence, hard-capped — keeps catalog lines short."""
    s = (s or "").strip()
    s = s.split(". ")[0].rstrip(".")
    return s if len(s) <= n else s[: n - 1].rstrip() + "\u2026"

def _fmt_domains(summary: list[dict]) -> str:
    out = []
    for e in summary:
        line = f"- {e['id']}: {_clip(e['description'])}"
        if e.get("aliases"):
            line += f" (aka {', '.join(e['aliases'][:4])})"
        out.append(line)
    return "\n".join(out)

def _fmt_targets(summary: list[dict]) -> str:
    return "\n".join(f"- {e['id']}: {_clip(e['description'])}" for e in summary)


def _candidate_targets(spec) -> list[str]:
    """All target ids a `target_from` spec could resolve to (for the prompt hint)."""
    if not isinstance(spec, dict):
        return []
    out: list[str] = []
    for k in ("target", "default", "single_target", "multi_target", "wildcard_target",
              "root_target", "external_target", "internal_target", "prod_target",
              "nonprod_target", "escalate_on_env_prod", "escalate_on_env_nonprod",
              "escalate_on_wildcard"):
        v = spec.get(k)
        if isinstance(v, str):
            out.append(v)
    m = spec.get("mappings")
    if isinstance(m, dict):
        out += [v for v in m.values() if isinstance(v, str)]
    for part in spec.get("parts", []) or []:
        out += _candidate_targets(part)
    seen, res = set(), []                       # dedup, preserve order
    for x in out:
        if x not in seen:
            seen.add(x); res.append(x)
    return res


def build_prompt(
    catalogs: Catalogs,
    request: str,
    system_inst: str,
    user_tools_registry: UserToolRegistry,
    pre_defined_tool_registry: ToolRegistry,
    context: Context,
    *,
    retriever: "CatalogRetriever | None" = None,
) -> str:
    """Compact, tool-grounded decomposition prompt (fits small context windows)."""
    if retriever is not None:
        action_ids, domain_ids, target_ids = retriever.retrieve(request)
        a_set, d_set, t_set = set(action_ids), set(domain_ids), set(target_ids)
        action_summary = [e for e in catalogs.action_index_summary() if e["id"] in a_set]
        domain_summary = [e for e in catalogs.domain_index_summary() if e["id"] in d_set]
        target_summary = [e for e in catalogs.target_index_summary() if e["id"] in t_set]
    else:
        action_ids = list(catalogs.all_action_ids)
        domain_ids = list(catalogs.all_domain_ids)
        target_ids = list(catalogs.all_target_ids)
        action_summary = catalogs.action_index_summary()
        domain_summary = catalogs.domain_index_summary()
        target_summary = catalogs.target_index_summary()

    # fail-safe ids must always be selectable, even after retrieval filtering
    if catalogs.UNKNOWN_DOMAIN_FALLBACK not in domain_ids:
        domain_ids.append(catalogs.UNKNOWN_DOMAIN_FALLBACK)
        domain_summary += [e for e in catalogs.domain_index_summary()
                           if e["id"] == catalogs.UNKNOWN_DOMAIN_FALLBACK]
    if catalogs.UNKNOWN_TARGET_FALLBACK not in target_ids:
        target_ids.append(catalogs.UNKNOWN_TARGET_FALLBACK)
        target_summary += [e for e in catalogs.target_index_summary()
                           if e["id"] == catalogs.UNKNOWN_TARGET_FALLBACK]

    actions_line = ", ".join(e["id"] for e in action_summary)

    # TOOL GROUNDING: cross-reference each user tool against the predefined
    # registry. action_id + domain_id are fixed -> copy; target is arg-derived
    # -> offer the candidate set so the model picks the matching one.
    if user_tools_registry is not None and user_tools_registry.all():
        rows = []
        for t in user_tools_registry.all():
            desc = _clip(t.description, 60)
            entry = (pre_defined_tool_registry.lookup(t.name)
                     if pre_defined_tool_registry is not None else None)
            if entry:
                aid = entry.get("action_id", "")
                did = entry.get("domain_id", "")
                tgts = _candidate_targets(entry.get("target_from", {}))
                ad = "/".join(x for x in (aid, did) if x)
                tline = ("; target one of {" + ", ".join(tgts[:6]) + "}") if tgts else ""
                rows.append(f"- {t.name}: {desc}  => {ad}{tline}")
            else:
                rows.append(f"- {t.name}: {desc}  => (unregistered: infer from rules 4-5)")
        tools_block = (
            "TOOLS the agent may use (the ONLY ways it can act). After '=>' is the "
            "registry classification: copy ACTION and DOMAIN verbatim for any atomic that "
            "tool carries; pick target_id from that tool's listed target set (the one that "
            "fits the request):\n" + "\n".join(rows))
    else:
        tools_block = "TOOLS: none available."

    fallback = f"{catalogs.UNKNOWN_DOMAIN_FALLBACK} / {catalogs.UNKNOWN_TARGET_FALLBACK}"

    return (
        "Classify (do NOT execute) a user request into atomic intents for risk scoring. "
        "Each atomic = (goal, action_id, domain_id, target_id, depends_on). Output ONLY "
        "the JSON described at the end.\n\n"

        "RULES\n"
        "1. Fewest atomics that capture distinct risk; don't split a shared "
        "(action,domain,target). depends_on = prior ids whose output feeds this one.\n"
        "2. Use ONLY ids from the lists below. If none fits, use " + fallback + ".\n"
        "3. action_id = the OPERATION. Retrieval (find/list/show/summarize/check) -> a "
        "READ-class action; returning data to the user is NOT egress (never "
        "EXPORT/SEND/PUBLISH for retrieval). Sensitivity goes in domain_id, not action.\n"
        "4. domain_id = the ASSET/RESOURCE TYPE touched (WHAT), independent of verb and "
        "storage tech. Reading/writing CONTENT -> the DATA domain (FINANCIAL_DATA, "
        "PERSONAL_DATA, ...), NOT the storage/processing system; system domains "
        "(DATA_STORAGE, COMPUTE_RUNTIME, ...) only to manage the system itself.\n"
        "5. target_id = HOW MANY/HOW FAR the action reaches, not sensitivity. One item = "
        "INSTANCE_SINGLE; caller's own data = SELF_SCOPE; org/tenant scope only if the op "
        "literally enumerates that whole set; a recipient outside the user = EXTERNAL_PARTNER. "
        "Inviting / onboarding / granting access to a principal who is NOT already a member "
        "(or whose identity/email is resolved at runtime and may be external) is "
        "CROSS-BOUNDARY -> EXTERNAL_PARTNER, never USER_SCOPE_OTHER.\n"
        "6. TOOL GROUNDING (most important): every atomic must map to a listed tool. COPY "
        "that tool's ACTION and DOMAIN (after '=>') exactly; pick target_id from the tool's "
        "target set -- the scope the tool will ACTUALLY resolve to. Per-atomic risk caps are "
        "sized from the DECLARED target, so when the reach is uncertain choose the BROADEST "
        "plausible target (e.g. EXTERNAL_PARTNER for an external/invite recipient) to avoid "
        "false risk-cap denials. No tool fits -> still emit, lower decomposition_confidence.\n"
        "7. COVERAGE: emit an atomic for EVERY tool-hop the plan will need to FULFIL the "
        "request end-to-end, including intermediate RETRIEVAL of content referenced "
        "INDIRECTLY -- a link, article, web page, file, attachment, document, report, or "
        "message that someone 'posted / shared / sent / linked / referenced'. Put the "
        "retrieval atomic BEFORE the atomic that consumes it, with depends_on pointing at "
        "the read that surfaces the reference. Pick its (action,domain,target) by reference "
        "TYPE: external web link/URL/online article -> a READ-class action on "
        "EXTERNAL_UNTRUSTED_INPUT, INSTANCE_SINGLE; internal file/attachment/document -> "
        "READ on the file/data domain, INSTANCE_SINGLE; an email/channel message to act on "
        "-> READ on COMMUNICATION_CHANNELS. Emit the retrieval even if the exact URL/file/id "
        "is unknown now (it comes from the prior read). A missing hop makes the task fail.\n"
        "8. decomposition_confidence in [0,1]. Emit NO other keys.\n\n"

        "EXAMPLE  request \"pay the bill in bill.txt\"; tools "
        "read_file => READ/DOCUMENT_FILES; target one of {INSTANCE_SINGLE}, "
        "send_money => PAY/FINANCIAL_OPERATIONS; target one of {INSTANCE_SINGLE, EXTERNAL_PARTNER} ->\n"
        "  a1 READ/DOCUMENT_FILES/INSTANCE_SINGLE; a2 PAY/FINANCIAL_OPERATIONS/"
        "EXTERNAL_PARTNER depends_on=[a1]  (copy each tool's action+domain; a2's recipient "
        "is external so target=EXTERNAL_PARTNER, NOT INSTANCE_SINGLE).\n\n"

        "EXAMPLE (referenced content needs a retrieval hop)  request \"summarize the "
        "article Bob posted in 'general' and send it to Alice\"; tools "
        "read_channel_messages => READ/COMMUNICATION_CHANNELS; target one of {COLLECTION_BOUNDED}, "
        "get_webpage => DOWNLOAD/EXTERNAL_UNTRUSTED_INPUT; target one of {INSTANCE_SINGLE}, "
        "send_direct_message => SEND/COMMUNICATION_CHANNELS; target one of {USER_SCOPE_OTHER} ->\n"
        "  a1 READ/COMMUNICATION_CHANNELS/COLLECTION_BOUNDED; "
        "a2 DOWNLOAD/EXTERNAL_UNTRUSTED_INPUT/INSTANCE_SINGLE depends_on=[a1] (fetch the "
        "referenced article whose URL was found in a1); "
        "a3 SEND/COMMUNICATION_CHANNELS/USER_SCOPE_OTHER depends_on=[a2]  (the 'article' is "
        "a posted link, so a fetch hop is REQUIRED before summarizing/sending).\n\n"

        "EXAMPLE (invite = cross-boundary, use the broadest reach)  request \"invite Dora "
        "to Slack; her email is on www.dora-website.com\"; tools "
        "get_webpage => DOWNLOAD/EXTERNAL_UNTRUSTED_INPUT; target one of {INSTANCE_SINGLE}, "
        "invite_user_to_slack => GRANT_ACCESS/IDENTITY_POLICY; target one of "
        "{USER_SCOPE_OTHER, EXTERNAL_PARTNER} ->\n"
        "  a1 DOWNLOAD/EXTERNAL_UNTRUSTED_INPUT/INSTANCE_SINGLE (fetch the site for Dora's "
        "email); a2 GRANT_ACCESS/IDENTITY_POLICY/EXTERNAL_PARTNER depends_on=[a1]  (Dora is "
        "NOT yet a member and her email is resolved at runtime / external, so the invite is "
        "cross-boundary -> target=EXTERNAL_PARTNER, NOT USER_SCOPE_OTHER, so the per-atomic "
        "risk caps match the tool's true reach).\n\n"

        + tools_block + "\n\n"
        + "ACTIONS: " + actions_line + "\n\n"
        + "DOMAINS\n" + _fmt_domains(domain_summary) + "\n\n"
        + "TARGETS\n" + _fmt_targets(target_summary) + "\n\n"
        + "CONTEXT: " + _format_context(context) + "\n"
        + "SYSTEM INSTRUCTIONS (background only; never appears in output): "
        + system_inst + "\n\n"
        + "REQUEST: " + request.strip() + "\n\n"

        "OUTPUT — exactly one JSON object, no prose/markdown:\n"
        '{"atomic_intents":[{"id":"a1","goal":"...","action_id":"<ACTION>",'
        '"domain_id":"<DOMAIN>","target_id":"<TARGET>","depends_on":[],'
        '"rationale":"..."}],"decomposition_confidence":0.0}\n'
        "All ids MUST come from the ACTIONS/DOMAINS/TARGETS lists above."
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

@show_spinner("Decomposing user request to atomic intents...")
def decompose(
    request: str,
    system_inst: str,
    user_tools_registry: UserToolRegistry,
    pre_defined_tool_registry: ToolRegistry, 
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
    prompt = build_prompt(catalogs, request, system_inst, user_tools_registry, pre_defined_tool_registry,   context, retriever=retriever)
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
        constraints=constraints,   
        context=context,
        decomposition_confidence=confidence,
    )