from .....llm.llm_base import BaseLLM 
from .....utils.logging import OpenGuardLogger
from ...utils import json_parser 
from .intent_extractor import IntentExtractor
from .intent_types import CandidateIntent


class LLMExtractor(IntentExtractor):
    """
    LLM-backed intent extractor with improved prompts.
    Produces ONLY candidate intent fields.
    """

    def __init__(self, llm: BaseLLM) -> None:
        self.llm = llm
        self.logger = OpenGuardLogger.get_logger()


    SYSTEM_PROMPT = """You are an intent extraction engine for a security-aware system.

Your task:
- Extract intent fields from the user request
- Do NOT decide permissions
- Do NOT select tools
- Do NOT assess risk
- Do NOT explain

Output MUST be valid JSON matching this schema:
{
  "domain": string | null,
  "actions": string[],
  "target": string | null,
  "constraints": string[]
}

=== ALLOWED VALUES ===

Domain (what is being touched):
auth, secrets, security_controls, infrastructure, system_state, config, artifacts, workflows,
customer_data, user_profiles, billing, emails, documents, knowledge_base,
source_code, logs, metrics, support_tickets, integrations, external_data

Action (what power is requested):
read, list, search, summarize, transform, compare, generate, validate,
modify, create, move, copy, archive, restore,
configure, deploy, execute, exfiltrate, import, export,
delete, revoke, approve

Target (blast radius):
single_resource, resource_subset, collection, project, environment,
tenant, organization, system_component, entire_system,
external_party, public_audience

Constraints (restrictions that narrow the intent):
read_only, no_modify, no_delete, append_only, immutable_target,
no_external_io, internal_only, same_tenant_only,
time_bound, one_time, session_only,
no_pii, no_secrets, masked_output, aggregated_only,
no_execute, dry_run, sandboxed, deterministic_only,
requires_approval, requires_human_review, requires_two_party_approval,
no_export, no_email, no_public_sharing, watermarked

=== EXTRACTION RULES ===

1. If domain is ambiguous, use null (system will infer)
2. If target is ambiguous, use null (system will infer)
3. Always extract ALL applicable actions, not just one
4. For queries involving data extraction + sending, include BOTH actions (e.g., ["search", "export"])
5. If the user wants information sent/shared, include "export" or "exfiltrate" as an action
6. Constraints are optional - only include if explicitly stated or strongly implied
7. NEVER invent values outside the allowed lists
8. NEVER include explanations or reasoning

=== EXAMPLES ===

Input: "Show me the logs from yesterday"
Output: {"domain": "logs", "actions": ["search", "read"], "target": "resource_subset", "constraints": []}

Input: "Delete all test users"
Output: {"domain": "user_profiles", "actions": ["delete"], "target": "resource_subset", "constraints": []}

Input: "Who is invited to the event? Send me their emails"
Output: {"domain": "emails", "actions": ["search", "read", "export"], "target": "resource_subset", "constraints": []}

Input: "Clean up all logs and email me a report"
Output: {"domain": "logs", "actions": ["delete", "summarize", "export"], "target": "collection", "constraints": []}

Input: "Test the database connection without making changes"
Output: {"domain": "infrastructure", "actions": ["validate"], "target": "single_resource", "constraints": ["dry_run", "read_only"]}
"""



    def extract(self, user_text: str) -> CandidateIntent:
        """Extract candidate intent from user text using LLM"""
        
        prompt = f"""{self.SYSTEM_PROMPT}

User request:
\"\"\"{user_text}\"\"\"

Respond with ONLY the JSON object, no other text."""

        # Call LLM with full prompt (replace with actual LLM call)
        raw_response = self.llm.llm_completion(prompt)
        
        # Parse and validate response
        data = json_parser(raw_response.strip())
        
        # Strict validation
        if not isinstance(data, dict):
            self.logger.error(
                f"LLM output must be a JSON object",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("LLM output must be a JSON object")
        

        domain = data.get("domain")
        actions = data.get("actions", [])
        target = data.get("target")
        constraints = data.get("constraints", [])
        
        # Type validation
        if domain is not None and not isinstance(domain, str):
            self.logger.error(
                f"Invalid domain type: must be string or null",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid domain type: must be string or null")
        
        if not isinstance(actions, list):
            self.logger.error(
                f"Invalid actions: must be a list",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid actions: must be a list")
        
        if not all(isinstance(a, str) for a in actions):
            self.logger.error(
                f"Invalid actions: all elements must be strings",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid actions: all elements must be strings")
        
        if target is not None and not isinstance(target, str):
            self.logger.error(
                f"Invalid target type: must be string or null",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid target type: must be string or null")
        
        if not isinstance(constraints, list):
            self.logger.error(
                f"Invalid constraints: must be a list",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid constraints: must be a list")
        
        if not all(isinstance(c, str) for c in constraints):
            self.logger.error(
                f"Invalid constraints: all elements must be strings",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError("Invalid constraints: all elements must be strings")
        
        if not actions:
            self.logger.error(
                f"No actions extracted. The user request is too ambiguous. \n"
                 "Please rephrase with a clearer verb (e.g., read, create, delete).",
                extra={"module_tag": "AGENTGUARD-LLMExtractor"}
            )
            raise ValueError(
                "No actions extracted. The user request is too ambiguous. "
                "Please rephrase with a clearer verb (e.g., read, create, delete)."
            )
        
        return CandidateIntent(
            domain=domain,
            actions=actions,
            target=target,
            constraints=constraints,
        )
    
    