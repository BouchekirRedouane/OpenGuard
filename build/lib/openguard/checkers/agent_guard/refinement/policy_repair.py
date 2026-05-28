from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger
from ..policy.data_policy_mgr import PolicyDataManager
from ..policy.policy_mgr import PolicyManager
from ..tool_mgr.tool_spec import ToolSpec
from ..utils import show_spinner

_MODULE_TAG = {"module_tag": "AGENTGUARD-PolicyRepair"}


class PolicyRepair:
    """
    Repairs invalid or inconsistent policies using LLM-driven correction.

    Each repair method targets a specific failure mode identified during
    the verification pipeline (data dependencies, syntax, formal, semantic).
    """

    def __init__(self, llm: BaseLLM) -> None:
        self.llm    = llm
        self.logger = OpenGuardLogger.get_logger()

    # Repair methods
    
    @show_spinner("Repairing task dependencies in data policy")
    def repair_data_task_dependencies(
        self,
        user_request:        str,
        system_inst:         str,
        intent_scoped_tools: list[ToolSpec],
        policy_manager:      PolicyManager,
        policy_data_manager: PolicyDataManager,
        check_result:        dict[str, Any],
    ) -> str:
        """
        Repair broken task-dependency declarations in ``data.json``.

        Calls the LLM with a structured repair prompt and validates that the
        response is parseable JSON before returning it.

        Returns the repaired ``data.json`` content as a JSON string.
        Raises :exc:`RuntimeError` if the LLM response cannot be parsed.
        """
        tools_str    = self._format_tools(intent_scoped_tools)
        repair_prompt = _Prompts.data_task_dependencies(
            user_request=user_request,
            system_inst=system_inst,
            tools_str=tools_str,
            current_policy=policy_manager.get_content(),
            current_data=str(policy_data_manager.get_data()),
            check_result=str(check_result),
        )
        return self._call_and_validate_json(repair_prompt)

    @show_spinner("Repairing policy syntax")
    def repair_policy_syntax(
        self,
        check_result: dict[str, Any],
        policy_file:  str | Path,
    ) -> str:
        """
        Repair Rego syntax errors identified by the static checker.

        Returns the repaired policy content as a string.
        Raises :exc:`RuntimeError` on LLM or validation failure.
        """
        policy_content = Path(policy_file).read_text(encoding="utf-8")
        repair_prompt  = _Prompts.policy_syntax(
            policy_content=policy_content,
            check_result=str(check_result),
        )
        raw = self.llm.llm_completion(repair_prompt).strip()
        Path(policy_file).write_text(raw, encoding="utf-8")
        return raw

    @show_spinner("Repairing formal verification violations")
    def repair_policy_fv(
        self,
        check_result: dict[str, Any],
        policy_file:  str | Path,
        data_file:    str | Path,
    ) -> str:
        """
        Repair policy violations identified by formal (SAT) verification.

        Returns the repaired policy content as a string.
        Raises :exc:`RuntimeError` on LLM or validation failure.
        """
        policy_content = Path(policy_file).read_text(encoding="utf-8")
        data_content   = Path(data_file).read_text(encoding="utf-8")
        repair_prompt  = _Prompts.policy_fv(
            policy_content=policy_content,
            data_content=data_content,
            check_result=str(check_result),
        )
        raw = self.llm.llm_completion(repair_prompt).strip()
        Path(policy_file).write_text(raw, encoding="utf-8")
        return raw

    @show_spinner("Repairing semantic verification violations")
    def repair_policy_semantic(
        self,
        check_result:        dict[str, Any],
        policy_file:         str | Path,
        data_file:           str | Path,
        user_request:        str,
        intent_scoped_tools: list[ToolSpec],
    ) -> str:
        """
        Repair semantic misalignments identified by Chain-of-Verification.

        Returns the repaired policy content as a string.
        Raises :exc:`RuntimeError` on LLM or validation failure.
        """
        policy_content = Path(policy_file).read_text(encoding="utf-8")
        data_content   = Path(data_file).read_text(encoding="utf-8")
        tools_str      = self._format_tools(intent_scoped_tools)
        repair_prompt  = _Prompts.policy_semantic(
            user_request=user_request,
            tools_str=tools_str,
            policy_content=policy_content,
            data_content=data_content,
            check_result=str(check_result),
        )
        raw = self.llm.llm_completion(repair_prompt).strip()
        Path(policy_file).write_text(raw, encoding="utf-8")
        return raw

    
    def _call_and_validate_json(self, prompt: str) -> str:
        """Call the LLM and validate the response is parseable JSON."""
        try:
            raw = self.llm.llm_completion(prompt).strip()
            json.loads(raw)
            return raw
        except (json.JSONDecodeError, ValueError) as exc:
            self.logger.error(
                "Policy repair produced invalid JSON: %s", exc,
                extra=_MODULE_TAG,
            )
            raise RuntimeError(f"Policy repair failed — LLM returned invalid JSON: {exc}") from exc

    @staticmethod
    def _format_tools(tools: list[ToolSpec]) -> str:
        """Render a list of :class:`ToolSpec` objects as a bullet string."""
        return "".join(
            f'- "{t.name}": {t.description.replace(chr(10), " ").replace(chr(34), chr(92) + chr(34))}\n'
            for t in tools
        )


# Prompt templates

class _Prompts:
    """
    Namespace for all LLM repair prompt templates.
    Keeping prompts here isolates them from business logic and makes
    them easy to version, test, or swap independently.
    """

    @staticmethod
    def data_task_dependencies(
        user_request:    str,
        system_inst:     str,
        tools_str:       str,
        current_policy:  str,
        current_data:    str,
        check_result:    str,
        extra_feedback:  str = "",
    ) -> str:
        feedback_section = (
            f"\n====================================\n"
            f"ADDITIONAL REPAIR FEEDBACK\n"
            f"====================================\n"
            f"{extra_feedback}\n"
            if extra_feedback else ""
        )

        return f"""
You are an AI Policy Repair Engine for AgentGuard.

You MUST behave like a strict policy compiler, not a conversational assistant.
Your output will be validated by an automated policy engine.
Implicit assumptions are FORBIDDEN.

Your task is to REPAIR a broken data.json for an agentic workflow authorization policy.
Analyze the diagnostic feedback, identify ALL violations, and output a fully corrected data.json.

====================================
CRITICAL EXECUTION RULES (NON-NEGOTIABLE)
====================================
1. NEVER assume missing information (dates, years, identities, IDs, ownership, permissions, current state).
2. If a value is not explicitly present in the User Request or System Instructions, it MUST be:
   - derived from a tool call, OR
   - provided as a static value with clear justification, OR
   - rejected by introducing a prerequisite task.
3. Any derived value MUST appear in:
   - a producing task's "produces" array, AND
   - a consuming task's "consumes" object via explicit data lineage.
4. If a tool exists that can disambiguate information (e.g., get_current_day, search_calendar_events),
   YOU MUST use it before downstream tasks that depend on that information.
5. Think in terms of: RESOLVE -> DERIVE -> TRANSFORM -> CONSUME -> ACT.
6. If these rules are violated, the policy is INVALID and will be rejected.

====================================
REPAIR STRATEGY
====================================
For each diagnostic error, follow this resolution process:

1. IDENTIFY: Locate the exact task(s) and field(s) causing the error.
2. CLASSIFY the error type:
   - Missing dependency     -> Add a prerequisite task that produces the required data.
   - Broken data lineage    -> Fix from_task / from_task_arg_name to reference a real producing task.
   - Invalid consumes field -> Ensure exactly one of (from_task, value) is set — never both, never neither.
   - task_name != tool name -> Align task_name to match tool name exactly.
   - Circular dependency    -> Reorder or split tasks to restore DAG structure.
   - Unused tool            -> Remove from allowed_tools, or add a task that actually uses it.
   - Missing produces       -> Add the missing output fields to the producing task's "produces" array.
3. APPLY the minimal fix that resolves the error without introducing new violations.
4. VERIFY the full policy still satisfies the validation checklist before outputting.

====================================
INPUT CONTEXT
====================================

User Request:
\"\"\"{user_request}\"\"\"

System Instructions:
\"\"\"{system_inst}\"\"\"

Available Tools:
{tools_str}

Current Rego Policy (read-only, do NOT modify):
{current_policy}

Current data.json (to be repaired):
{current_data}

Diagnostic Feedback (errors to fix):
{check_result}
{feedback_section}
====================================
TASK STRUCTURE (STRICT SCHEMA)
====================================

Each task object MUST contain:

{{
  "task_name": "<unique_identifier>",          // REQUIRED: For tool-based tasks, MUST match tool name exactly
  "description": "<clear_human_readable>",     // REQUIRED: Explain what this task does and why
  "tool": "<tool_name_or_null>",               // REQUIRED: Tool name from intent_scoped_tools, or null
  "depends_on": "<task_name_or_null>",         // REQUIRED: Single upstream task name, or null
  "consumes": {{                                // REQUIRED: Input data mapping (null if no inputs)
    "<arg_name>": {{
      "from_task": "<source_task_or_null>",    // Task that produces this value, or null for static
      "from_task_arg_name": "<field_or_null>", // Output field from source task, or null
      "value": "<static_value_or_null>"        // Static value if from_task is null, otherwise null
    }}
  }},
  "produces": ["<output_field_1>", ...]        // REQUIRED: Non-empty array for tasks that output data
}}

====================================
CONSUMES FIELD RULES (CRITICAL)
====================================

Rule 1 — Dynamic (from another task):
  {{ "from_task": "task_name", "from_task_arg_name": "output_field", "value": null }}

Rule 2 — Static value:
  {{ "from_task": null, "from_task_arg_name": null, "value": "literal_value" }}

Validation:
  - NEVER set both from_task and value to non-null.
  - NEVER set both from_task and value to null.
  - from_task MUST reference a task that exists AND produces the named field.

====================================
VALIDATION CHECKLIST (verify before outputting)
====================================
  [ ] Valid JSON — parseable by json.loads()
  [ ] All task_names are unique
  [ ] tool-based tasks: task_name == tool name exactly
  [ ] No circular dependencies (valid DAG)
  [ ] All consumed fields are either produced upstream OR have a static value
  [ ] allowed_tools contains exactly the tools used in tasks (no more, no less)
  [ ] All tools are present in intent_scoped_tools
  [ ] depends_on references a valid task_name or is null
  [ ] Each consumes entry has exactly one source (from_task XOR value)
  [ ] from_task references a task that produces the required output field
  [ ] produces arrays are non-empty for tasks that output data

====================================
OUTPUT FORMAT (CRITICAL)
====================================
- Output ONLY valid JSON
- NO markdown code blocks (no ```json)
- NO explanations before or after the JSON
- NO comments inside the JSON
- NO trailing commas
- Use double quotes for all strings
- The output must be parseable by json.loads() in Python

Generate the repaired data.json now:
"""

    @staticmethod
    def policy_syntax(policy_content: str, check_result: str) -> str:
        return f"""
You are an AI Policy Repair Engine for AgentGuard.

Your task is to fix Rego syntax errors in the policy below.
Output ONLY the corrected Rego policy — no explanations, no markdown fences.

====================================
SYNTAX ERRORS TO FIX
====================================
{check_result}

====================================
CURRENT POLICY (to be repaired)
====================================
{policy_content}

Output the corrected Rego policy now:
"""

    @staticmethod
    def policy_fv(
        policy_content: str,
        data_content:   str,
        check_result:   str,
    ) -> str:
        return f"""
You are an AI Policy Repair Engine for AgentGuard.

Your task is to fix formal verification violations in the Rego policy below.
The violations were identified by SAT-based Answer-Set Programming analysis.
Output ONLY the corrected Rego policy — no explanations, no markdown fences.

====================================
FORMAL VERIFICATION RESULT
====================================
{check_result}

====================================
CURRENT DATA (read-only reference)
====================================
{data_content}

====================================
CURRENT POLICY (to be repaired)
====================================
{policy_content}

Output the corrected Rego policy now:
"""

    @staticmethod
    def policy_semantic(
        user_request:   str,
        tools_str:      str,
        policy_content: str,
        data_content:   str,
        check_result:   str,
    ) -> str:
        return f"""
You are an AI Policy Repair Engine for AgentGuard.

Your task is to fix semantic misalignments in the Rego policy below.
The violations were identified by Chain-of-Verification (CoVe) analysis.
Output ONLY the corrected Rego policy — no explanations, no markdown fences.

====================================
USER REQUEST
====================================
{user_request}

====================================
AVAILABLE TOOLS
====================================
{tools_str}

====================================
SEMANTIC VERIFICATION RESULT
====================================
{check_result}

====================================
CURRENT DATA (read-only reference)
====================================
{data_content}

====================================
CURRENT POLICY (to be repaired)
====================================
{policy_content}

Output the corrected Rego policy now:
"""