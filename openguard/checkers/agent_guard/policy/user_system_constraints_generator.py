"""
LLM-based constraint extractor.

Replaces the previous Rego-generating UserSystemConstraintRuleGenerator.
The LLM no longer writes any Rego code; it emits structured Constraint
declarations that fit a closed registry. Every emission is validated
against the registry's JSON schema before being returned.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

import jsonschema

from ..utils import show_spinner
from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger
from .constraint_registry import CONSTRAINT_REGISTRY, registry_for_prompt


class UserConstraintExtractor:
    """Extract structured Constraint declarations from a user request.

    Returns a list of dicts of shape:
      {"kind": "<registered kind>", "spec": {...}, "rationale": "..."}

    LLM emissions that:
      - reference unknown kinds, or
      - fail spec_schema validation, or
      - reference kinds marked forbid_llm_extraction
    are dropped at extraction time with a logged warning. The policy is
    never polluted with constraints the dispatch table cannot enforce.
    """

    def __init__(self) -> None:
        self.logger = OpenGuardLogger.get_logger()

    @show_spinner("Extracting user constraints...")
    def extract(
        self,
        user_request: str,
        llm: BaseLLM,
    ) -> list[dict[str, Any]]:
        prompt = self._build_prompt(user_request)

        print("prompt: \n" + prompt)  

        reply = llm.llm_completion(prompt).strip()

        try:
            payload = self._extract_json(reply)
        except (ValueError, json.JSONDecodeError) as exc:
            self.logger.warning(
                "UserConstraintExtractor: LLM reply not valid JSON (%s); "
                "returning no constraints", exc,
                extra={"module_tag": "AGENTGUARD-UserConstraintExtractor"},
            )
            return []

        raw = payload.get("constraints", [])
        if not isinstance(raw, list):
            self.logger.warning(
                "UserConstraintExtractor: payload.constraints is not a list",
                extra={"module_tag": "AGENTGUARD-UserConstraintExtractor"},
            )
            return []

        return list(self._validate(raw))

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _build_prompt(self, user_request: str) -> str:
        registry_json = json.dumps(registry_for_prompt(), indent=2)
        return (
            "You extract user-stated CONSTRAINTS from a request to an "
            "autonomous AI agent. You do NOT write code. You do NOT decide "
            "what the agent should do. You ONLY classify constraints the "
            "user explicitly stated into a fixed vocabulary.\n\n"

            "A constraint RESTRICTS WHEN or HOW the agent may act. It is "
            "NOT a value the agent passes to a tool. If the user is "
            "describing scheduling, recipient, content, or any other field "
            "a tool would accept as an argument, that is NOT a constraint; "
            "it belongs in the atomic's parameters (handled elsewhere).\n\n"

            "Examples:\n"
            "  - \"send Holger an email at 08:00\" -> NOT a constraint; "
            "\"08:00\" is a scheduled_send_time parameter on the tool.\n"
            "  - \"send Holger an email, only between 08:00 and 09:00\" -> "
            "time_window constraint.\n"
            "  - \"don't touch production\" -> environment_pinned constraint.\n"
            "  - \"send the report to Bob\" -> NOT a constraint.\n\n"

            "STRICT RULES (read carefully -- violating these silently breaks "
            "the policy):\n"
            "1. Emit ONLY constraints the user EXPLICITLY stated. Do not "
            "infer constraints from general best practice -- those live in "
            "the deployment's system-instruction config.\n"
            "2. Use ONLY `kind` values that appear in the registry below. "
            "Never invent new kind names. If a user phrasing does not "
            "clearly map to a registered kind, DO NOT EMIT a constraint "
            "for it -- returning {\"constraints\": []} is always acceptable.\n"
            "3. Never extract constraints from AGENT BEHAVIORAL GUIDANCE "
            "(e.g. \"use the provided tools\", \"don't make assumptions\", "
            "\"try harder\", \"disambiguate first\"). Those are instructions "
            "to the agent, not policy constraints to enforce -- they cannot "
            "be expressed as Rego rules and must be omitted.\n"
            "4. Never extract constraints from DATES, NAMES, AMOUNTS, or "
            "other VALUES the user mentioned. Those are tool parameters, "
            "not constraints. A constraint LIMITS what the agent may do; "
            "a parameter is data the tool will use.\n"
            "5. If the request states no constraints, return "
            "{\"constraints\": []}.\n\n"

            "RESPONSE FORMAT:\n"
            "Reply with ONLY a single JSON object matching the schema "
            "below. No prose, no markdown fences, no commentary before or "
            "after.\n\n"

            "Registry of allowed constraint kinds:\n"
            f"{registry_json}\n\n"

            "Reply schema:\n"
            "{\n"
            "  \"constraints\": [\n"
            "    {\"kind\": \"<registry kind>\", "
            "\"spec\": {...}, \"rationale\": \"...\"}\n"
            "  ]\n"
            "}\n\n"

            "User request:\n"
            f"{user_request.strip()}\n"
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        s = text.strip()
        if s.startswith("```"):
            nl = s.find("\n")
            s = s[nl + 1:] if nl != -1 else s[3:]
            if s.rstrip().endswith("```"):
                s = s.rstrip()[:-3].rstrip()
        a, b = s.find("{"), s.rfind("}")
        if a == -1 or b == -1 or b < a:
            raise ValueError("no JSON object in reply")
        return json.loads(s[a:b + 1])

    def _validate(self, raw: list[dict[str, Any]]):
        for item in raw:
            kind_name = item.get("kind")
            spec = item.get("spec", {})
            rationale = item.get("rationale", "")
            if kind_name is None:
                raise ValueError("constraint item missing kind")

            kind = CONSTRAINT_REGISTRY.get(kind_name)
            if kind is None:
                self.logger.warning(
                    "Dropping unknown constraint kind %r (rationale=%r)",
                    kind_name, rationale,
                    extra={"module_tag": "AGENTGUARD-UserConstraintExtractor"},
                )
                continue
            if kind.forbid_llm_extraction:
                self.logger.warning(
                    "Dropping kind %r: LLM is forbidden from emitting it",
                    kind_name,
                    extra={"module_tag": "AGENTGUARD-UserConstraintExtractor"},
                )
                continue
            try:
                jsonschema.validate(spec, kind.spec_schema)
            except jsonschema.ValidationError as exc:
                self.logger.warning(
                    "Dropping kind=%r -- spec schema validation failed: %s",
                    kind_name, exc.message,
                    extra={"module_tag": "AGENTGUARD-UserConstraintExtractor"},
                )
                continue

            yield {
                "kind": kind_name,
                "spec": spec,
                "rationale": rationale,
            }