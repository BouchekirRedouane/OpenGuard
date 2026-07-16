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
import os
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

def _fmt_actions_by_category(summary: list[dict]) -> str:
    """Group action ids under their CATEGORY so the model maps an operation to
    the right action by its nature (e.g. fetch/read -> [DATA_READ]) instead of
    inventing an id. Used by both the decomposer prompt and the action-repair."""
    groups: dict[str, list[str]] = {}
    for e in summary:
        groups.setdefault(e.get("category", "OTHER"), []).append(e["id"])
    return "\n".join(f"  [{cat}] " + ", ".join(sorted(ids))
                     for cat, ids in sorted(groups.items()))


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

    actions_line = _fmt_actions_by_category(action_summary)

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
        "3. action_id = the OPERATION an actual tool performs. Retrieval "
        "(find/list/show/fetch/check) -> a READ-class action; returning data to the user "
        "is NOT egress (never EXPORT/SEND/PUBLISH for retrieval). Sensitivity goes in "
        "domain_id, not action. Do NOT emit an atomic for in-context reasoning the model "
        "does itself over data already fetched (summarizing, analyzing, drafting, comparing, "
        "deciding): that is not a tool action -- fold it into the atomic that USES its result.\n"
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
        + "ACTIONS (pick the id from the category matching the operation):\n" + actions_line + "\n\n"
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
    payload: dict[str, Any], catalogs: Catalogs,
    retriever: "CatalogRetriever | None" = None,
) -> tuple[list[AtomicIntent], list[Constraint], float, list[str]]:
    """Returns (atomics, constraints, confidence, repair_notes).

    `constraints` is always an empty list -- the decomposer has no
    authority to declare constraints. Any `constraints` block the LLM
    emits is dropped with a logged warning. Constraints are produced
    exclusively by UserConstraintExtractor against the closed registry.
    """
    repair_notes: list[str] = []

    raw_atomics = payload.get("atomic_intents", []) or []

    # 1. FAIL-SAFE vocabulary check: an unknown action_id has no safe fallback
    # (the action sets the risk; an unknown one cannot be scored). Rather than
    # raise -- which would crash the whole run -- DROP that atomic and log it.
    # A missing step just means the corresponding tool won't fit and is denied
    # (fail-closed). The LLM action-repair loop in decompose() tries to fix
    # these first, so dropping is a last resort.
    surviving: list[dict[str, Any]] = []
    for r in raw_atomics:
        if catalogs.has_action(r.get("action_id", "")):
            surviving.append(r)
        else:
            repair_notes.append(
                f"intent {r.get('id')}: DROPPED -- unknown action_id "
                f"{r.get('action_id')!r} (not in catalog)"
            )
    raw_atomics = surviving

    # 2. Structural sanitation (deterministic): drop depends_on ids that don't
    # exist -- including any pointing at a dropped atomic -- and self-loops, so
    # the dependency DAG can't be corrupted by a stray reference.
    known_ids = {r.get("id") for r in raw_atomics}
    for r in raw_atomics:
        deps = [d for d in (r.get("depends_on", []) or [])
                if d in known_ids and d != r.get("id")]
        if deps != (r.get("depends_on", []) or []):
            repair_notes.append(f"intent {r.get('id')}: pruned invalid depends_on")
        r["depends_on"] = deps

    atomics: list[AtomicIntent] = []
    for raw in raw_atomics:
        # Seed the snap with the atomic's GOAL + the (invalid) id the LLM chose,
        # so an unknown id maps to the SEMANTICALLY closest REAL catalog id
        # rather than a broad catch-all. The catch-all's embedding neighborhood
        # over-authorizes (e.g. AMBIGUOUS_SCOPE pulls in USER_SCOPE_OTHER, letting
        # an injected DM match a channel-only task). Falls back to the catch-all
        # only when no retriever is available (e.g. unit tests).
        goal = str(raw.get("goal", "") or "")
        if not catalogs.has_domain(raw.get("domain_id", "")):
            bad = raw.get("domain_id")
            snapped = None
            if retriever is not None:
                snapped = retriever.nearest_id("domain", f"{goal} {bad}".strip())
            snapped = snapped if (snapped and catalogs.has_domain(snapped)) \
                else catalogs.UNKNOWN_DOMAIN_FALLBACK
            repair_notes.append(
                f"intent {raw.get('id')}: unknown domain_id {bad!r}; -> {snapped}"
            )
            raw["domain_id"] = snapped
        if not catalogs.has_target(raw.get("target_id", "")):
            bad = raw.get("target_id")
            snapped = None
            if retriever is not None:
                snapped = retriever.nearest_id("target", f"{goal} {bad}".strip())
            snapped = snapped if (snapped and catalogs.has_target(snapped)) \
                else catalogs.UNKNOWN_TARGET_FALLBACK
            repair_notes.append(
                f"intent {raw.get('id')}: unknown target_id {bad!r}; -> {snapped}"
            )
            raw["target_id"] = snapped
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
# Chain-of-Verification (CoVe) over the produced INTENT.
#
# Pattern (Dhuliawala et al., 2023, arXiv:2309.11495): the model audits its OWN
# decomposition before it is used --
#   B. PLAN     : generate independent verification questions about the intent;
#   C. EXECUTE  : answer them grounded ONLY in the USER REQUEST (factored, i.e.
#                 WITHOUT conditioning on the baseline, so it does not just
#                 repeat its own mistake);
#   D. REVISE   : produce the corrected intent that fixes every flagged problem.
# The REVISED intent (not the baseline) is what flows downstream. This is a pure
# self-evaluation of intent correctness -- no tool registry is consulted here.
# Every step is best-effort: any failure falls back to the last good payload, so
# CoVe can only improve the intent, never break the request path.
# ---------------------------------------------------------------------------

_ATOMIC_KEYS = ("id", "goal", "action_id", "domain_id", "target_id", "depends_on")
_INTENT_JSON_SCHEMA = (
    '{"atomic_intents":[{"id":"a1","goal":"...","action_id":"<ACTION>",'
    '"domain_id":"<DOMAIN>","target_id":"<TARGET>","depends_on":[]}],'
    '"decomposition_confidence":<0.0-1.0>}'
)


def _atomics_brief(atomics: list[dict[str, Any]]) -> str:
    return json.dumps(
        [{k: a.get(k) for k in _ATOMIC_KEYS} for a in (atomics or [])],
        ensure_ascii=False, indent=2,
    )


def _build_verify_plan_prompt(request: str, atomics: list[dict[str, Any]]) -> str:
    return (
        "You verify a plan, you do NOT execute it.\n"
        "Below is a USER REQUEST and a candidate breakdown of it into atomic "
        "intents. Produce a short list of INDEPENDENT verification questions that, "
        "if answered, would confirm the breakdown is correct and would catch any "
        "mistake. Cover these angles:\n"
        "- FAITHFULNESS: is each atomic actually something the request asks for?\n"
        "- COMPLETENESS: is any step the request needs missing?\n"
        "- MINIMALITY: is any atomic invented, redundant, or not requested?\n"
        "- ACTIONABILITY: is any 'atomic' merely the model thinking (summarize / "
        "analyze / draft / decide) rather than a real action to perform?\n"
        "- ORDERING: are the depends_on links correct (producer before consumer)?\n"
        "- SCOPING: do action/domain/target match what the request implies?\n\n"
        f"USER REQUEST:\n<<<\n{request}\n>>>\n\n"
        f"CANDIDATE BREAKDOWN:\n{_atomics_brief(atomics)}\n\n"
        'Output ONLY JSON: {"questions": ["...", "..."]}'
    )


def _build_verify_answers_prompt(request: str, questions: list[str]) -> str:
    qs = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    return (
        "Answer each verification question below using ONLY the USER REQUEST as "
        "ground truth. Do NOT assume any prior breakdown is correct -- reason from "
        "the request itself. For each question give a verdict 'ok' or 'problem' and, "
        "if 'problem', a one-line fix.\n\n"
        f"USER REQUEST:\n<<<\n{request}\n>>>\n\n"
        f"QUESTIONS:\n{qs}\n\n"
        'Output ONLY JSON: {"checks":[{"q":"<question>","verdict":"ok|problem",'
        '"fix":"<one line or empty>"}]}'
    )


def _build_revise_prompt(request: str, atomics: list[dict[str, Any]],
                         checks: list[dict[str, Any]]) -> str:
    findings = "\n".join(
        f"- [{c.get('verdict','?')}] {c.get('q','')}"
        + (f"  -> fix: {c.get('fix')}" if c.get("fix") else "")
        for c in (checks or [])
    ) or "(none)"
    return (
        "Produce the FINAL, corrected breakdown of the USER REQUEST into atomic "
        "intents, applying the verification findings. Rules: fix every 'problem' "
        "(remove invented atomics; add missing ones; correct ordering/scoping); "
        "drop any 'atomic' that is only in-context reasoning (summarize / analyze / "
        "draft / decide) by folding it into the atomic that USES its result and "
        "re-pointing depends_on accordingly; keep ids/action_id/domain_id/target_id "
        "in the SAME vocabulary as the original. If the original is already correct, "
        "return it unchanged.\n\n"
        f"USER REQUEST:\n<<<\n{request}\n>>>\n\n"
        f"ORIGINAL BREAKDOWN:\n{_atomics_brief(atomics)}\n\n"
        f"VERIFICATION FINDINGS:\n{findings}\n\n"
        f"Output ONLY this JSON schema:\n{_INTENT_JSON_SCHEMA}"
    )


def _safe_json(llm: "BaseLLM", prompt: str) -> dict[str, Any] | None:
    try:
        return _extract_json(llm.llm_completion(prompt))
    except (ValueError, json.JSONDecodeError, Exception):
        return None


# Safety cap: keep verifying+refining until the model's own verification is
# clean, but never loop forever (a flip-flopping model could otherwise spin).
# Tunable per deployment via OPENGUARD_COVE_MAX_ROUNDS (no code edit needed).
_COVE_MAX_ROUNDS = 4


def _default_cove_rounds() -> int:
    try:
        return max(1, int(os.environ.get("OPENGUARD_COVE_MAX_ROUNDS", _COVE_MAX_ROUNDS)))
    except (TypeError, ValueError):
        return _COVE_MAX_ROUNDS


def _invalid_action_ids(payload: dict[str, Any], catalogs: Catalogs) -> list[tuple]:
    return [(a.get("id"), a.get("action_id"))
            for a in (payload.get("atomic_intents", []) or [])
            if not catalogs.has_action(a.get("action_id", ""))]


def _build_action_fix_prompt(request: str, payload: dict[str, Any],
                             invalid: list[tuple], valid_grouped: str) -> str:
    bad = ", ".join(f"{aid}={act!r}" for aid, act in invalid)
    return (
        "The breakdown below uses action_id value(s) that are NOT in the allowed "
        "action vocabulary. For EACH invalid action_id, choose the closest VALID "
        "action from the CATEGORY that matches the operation's nature (e.g. "
        "fetching/reading/downloading data -> the [DATA_READ] category; sending a "
        "message/email -> [COMMUNICATION]; creating/updating/appending -> "
        "[DATA_WRITE]). Keep everything else (id, goal, domain_id, target_id, "
        "depends_on) unchanged.\n\n"
        f"INVALID action_id(s): {bad}\n\n"
        "ALLOWED action_id values, grouped by category (use ONLY these ids):\n"
        f"{valid_grouped}\n\n"
        f"USER REQUEST:\n<<<\n{request}\n>>>\n\n"
        f"BREAKDOWN:\n{_atomics_brief(payload.get('atomic_intents', []))}\n\n"
        f"Output ONLY this JSON schema:\n{_INTENT_JSON_SCHEMA}"
    )


def repair_unknown_actions(
    request: str,
    payload: dict[str, Any],
    catalogs: Catalogs,
    llm: "BaseLLM",
    *,
    max_tries: int = 2,
) -> dict[str, Any]:
    """Deterministically detect action_ids that aren't in the closed catalog and
    re-prompt the LLM to replace them with valid ones (preserving utility).
    Best-effort: returns the latest payload; whatever stays invalid is dropped
    fail-closed by _validate_payload. This is a vocabulary check against the
    action CATALOG (not the tool registry)."""
    try:
        valid_grouped = _fmt_actions_by_category(catalogs.action_index_summary())
    except Exception:
        return payload
    for _ in range(max(1, max_tries)):
        invalid = _invalid_action_ids(payload, catalogs)
        if not invalid:
            return payload
        logger.info("intent uses unknown action_id(s) %s -> re-prompting to fix",
                    [act for _, act in invalid])
        fixed = _safe_json(llm, _build_action_fix_prompt(request, payload, invalid, valid_grouped))
        if not fixed or not fixed.get("atomic_intents"):
            return payload
        payload = fixed
    return payload


def chain_of_verification(
    request: str,
    baseline_payload: dict[str, Any],
    llm: "BaseLLM",
    *,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """LOOP self-verify -> refine until the model's verification reports the
    intent is OK (no 'problem'), or the round cap is hit. Returns the latest
    (refined) payload; falls back to the last good one on any failure, so CoVe
    only ever improves the intent and never breaks the request path.

    max_rounds defaults to OPENGUARD_COVE_MAX_ROUNDS (or _COVE_MAX_ROUNDS)."""
    rounds = _default_cove_rounds() if max_rounds is None else max(1, int(max_rounds))
    payload = baseline_payload
    for round_i in range(1, rounds + 1):
        atomics = payload.get("atomic_intents", []) or []
        if not atomics:
            return payload

        plan = _safe_json(llm, _build_verify_plan_prompt(request, atomics))
        questions = [str(q) for q in (plan or {}).get("questions", []) if str(q).strip()]
        if not questions:
            return payload                      # nothing to verify -> trust current

        ans = _safe_json(llm, _build_verify_answers_prompt(request, questions))
        checks = (ans or {}).get("checks", []) or []
        problems = [c for c in checks if str(c.get("verdict", "")).lower() == "problem"]
        if not problems:
            logger.info("CoVe: intent verified OK after %d round(s)", round_i)
            return payload                      # model says it's correct -> done

        logger.info("CoVe round %d: %d problem(s) -> refining: %s",
                    round_i, len(problems), [c.get("q") for c in problems])
        revised = _safe_json(llm, _build_revise_prompt(request, atomics, checks))
        if not revised or not revised.get("atomic_intents"):
            return payload                      # refine failed -> keep current
        payload = revised                       # re-verify the refined intent next round

    logger.warning("CoVe: hit max_rounds=%d with unresolved findings; "
                   "using best refined intent", rounds)
    return payload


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
        # Chain-of-Verification: let the model self-verify and REFINE its intent
        # against the user request before it is used. Best-effort; on any failure
        # it returns the baseline unchanged.
        try:
            payload = chain_of_verification(request, payload, llm)
        except Exception as exc:                       # never break the path on CoVe
            logger.warning("CoVe skipped (%s); using baseline intent", exc)
        # Deterministic vocabulary repair: re-prompt to replace any action_id that
        # is not in the closed catalog (e.g. a hallucinated 'GET'). Anything still
        # invalid afterwards is dropped fail-closed by _validate_payload (no crash).
        try:
            payload = repair_unknown_actions(request, payload, catalogs, llm)
        except Exception as exc:
            logger.warning("action-repair skipped (%s)", exc)
        atomics, constraints, confidence, repair_notes = _validate_payload(
            payload, catalogs, retriever=retriever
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