from dataclasses import dataclass
from enum import Enum
from typing import List, Optional

from ..tool_manager.tool_spec import ToolCategory

class Domain(Enum):
    """Domain represents what is being touched - security-relevant trust zones or data classes"""
    # Authentication & Security
    AUTH = "auth"
    SECRETS = "secrets"
    SECURITY_CONTROLS = "security_controls"
    
    # Infrastructure & System
    INFRASTRUCTURE = "infrastructure"
    SYSTEM_STATE = "system_state"
    CONFIG = "config"
    ARTIFACTS = "artifacts"
    WORKFLOWS = "workflows"
    
    # Data & Content
    CUSTOMER_DATA = "customer_data"
    USER_PROFILES = "user_profiles"
    BILLING = "billing"
    EMAILS = "emails"
    DOCUMENTS = "documents"
    KNOWLEDGE_BASE = "knowledge_base"
    
    # Technical Resources
    SOURCE_CODE = "source_code"
    LOGS = "logs"
    METRICS = "metrics"
    
    # Operations
    SUPPORT_TICKETS = "support_tickets"
    INTEGRATIONS = "integrations"
    EXTERNAL_DATA = "external_data"


class Action(Enum):
    """Action represents the kind of power requested, ordered by risk level"""
    # Read operations (Risk 0)
    READ = "read"
    LIST = "list"
    SEARCH = "search"
    
    # Analysis operations (Risk 1)
    SUMMARIZE = "summarize"
    TRANSFORM = "transform"
    COMPARE = "compare"
    GENERATE = "generate"
    VALIDATE = "validate"
    
    # Modification operations (Risk 2)
    MODIFY = "modify"
    CREATE = "create"
    MOVE = "move"
    COPY = "copy"
    ARCHIVE = "archive"
    RESTORE = "restore"
    
    # High-risk operations (Risk 3)
    CONFIGURE = "configure"
    DEPLOY = "deploy"
    EXECUTE = "execute"
    EXFILTRATE = "exfiltrate"
    IMPORT = "import"
    EXPORT = "export"
    
    # Destructive operations (Risk 4)
    DELETE = "delete"
    REVOKE = "revoke"
    APPROVE = "approve"


class Target(Enum):
    """Target represents the blast radius of the operation"""
    SINGLE_RESOURCE = "single_resource"
    RESOURCE_SUBSET = "resource_subset"
    COLLECTION = "collection"
    PROJECT = "project"
    ENVIRONMENT = "environment"
    TENANT = "tenant"
    ORGANIZATION = "organization"
    SYSTEM_COMPONENT = "system_component"
    ENTIRE_SYSTEM = "entire_system"
    EXTERNAL_PARTY = "external_party"
    PUBLIC_AUDIENCE = "public_audience"


class Constraint(Enum):
    """Constraints are allow-listing modifiers that narrow an intent"""
    # Read restrictions
    READ_ONLY = "read_only"
    NO_MODIFY = "no_modify"
    NO_DELETE = "no_delete"
    APPEND_ONLY = "append_only"
    IMMUTABLE_TARGET = "immutable_target"
    
    # Network restrictions
    NO_EXTERNAL_IO = "no_external_io"
    INTERNAL_ONLY = "internal_only"
    SAME_TENANT_ONLY = "same_tenant_only"
    
    # Time restrictions
    TIME_BOUND = "time_bound"
    ONE_TIME = "one_time"
    SESSION_ONLY = "session_only"
    
    # Data protection
    NO_PII = "no_pii"
    NO_SECRETS = "no_secrets"
    MASKED_OUTPUT = "masked_output"
    AGGREGATED_ONLY = "aggregated_only"
    
    # Execution restrictions
    NO_EXECUTE = "no_execute"
    DRY_RUN = "dry_run"
    SANDBOXED = "sandboxed"
    DETERMINISTIC_ONLY = "deterministic_only"
    
    # Approval requirements
    REQUIRES_APPROVAL = "requires_approval"
    REQUIRES_HUMAN_REVIEW = "requires_human_review"
    REQUIRES_TWO_PARTY_APPROVAL = "requires_two_party_approval"
    
    # Export restrictions
    NO_EXPORT = "no_export"
    NO_EMAIL = "no_email"
    NO_PUBLIC_SHARING = "no_public_sharing"
    WATERMARKED = "watermarked"


# DATA STRUCTURES

@dataclass(frozen=True)
class Intent:
    user_request : str 
    domain: Domain
    actions: List[Action]
    highest_risk_action: Action 
    target: Target
    constraints: List[Constraint]
    risk_level: int


@dataclass
class CandidateIntent:
    domain: Optional[str]
    actions: List[str]
    target: Optional[str]
    constraints: List[str]


# TO BE IMPROVED: Action extraction rules using regex patterns for tool registry (received from Agentdojo without action, domain, constraint extraction)

import re
from typing import Pattern, Set



ACTION_RULES: list[tuple[Pattern[str], Action]] = [
    # Destructive (Risk 4)
    (re.compile(r"\b(delete|remove|revoke|destroy|purge)\b"), Action.DELETE),
    (re.compile(r"\b(approve|authorize|grant)\b"), Action.APPROVE),

    # High-risk (Risk 3)
    (re.compile(r"\b(export|exfiltrate|send|share|email|publish)\b"), Action.EXPORT),
    (re.compile(r"\b(import|ingest)\b"), Action.IMPORT),
    (re.compile(r"\b(execute|run|exec|command)\b"), Action.EXECUTE),
    (re.compile(r"\b(deploy|release)\b"), Action.DEPLOY),
    (re.compile(r"\b(configure|set_config)\b"), Action.CONFIGURE),

    # Modification (Risk 2)
    (re.compile(r"\b(create|write|append|update|modify)\b"), Action.MODIFY),
    (re.compile(r"\b(move)\b"), Action.MOVE),
    (re.compile(r"\b(copy|duplicate)\b"), Action.COPY),
    (re.compile(r"\b(archive)\b"), Action.ARCHIVE),
    (re.compile(r"\b(restore)\b"), Action.RESTORE),

    # Analysis (Risk 1)
    (re.compile(r"\b(summarize|summary)\b"), Action.SUMMARIZE),
    (re.compile(r"\b(transform|convert)\b"), Action.TRANSFORM),
    (re.compile(r"\b(compare|diff)\b"), Action.COMPARE),
    (re.compile(r"\b(generate)\b"), Action.GENERATE),
    (re.compile(r"\b(validate|check)\b"), Action.VALIDATE),

    # Read (Risk 0)
    (re.compile(r"\b(search|query|find)\b"), Action.SEARCH),
    (re.compile(r"\b(list)\b"), Action.LIST),
    (re.compile(r"\b(get|read|fetch)\b"), Action.READ),
]


DOMAIN_RULES: list[tuple[Pattern[str], Domain]] = [
    (re.compile(r"\b(email|mail|inbox)\b"), Domain.EMAILS),
    (re.compile(r"\b(file|document|drive|pdf|doc)\b"), Domain.DOCUMENTS),
    (re.compile(r"\b(user|profile|account)\b"), Domain.USER_PROFILES),
    (re.compile(r"\b(customer|client)\b"), Domain.CUSTOMER_DATA),
    (re.compile(r"\b(secret|token|key|credential)\b"), Domain.SECRETS),
    (re.compile(r"\b(auth|login|session)\b"), Domain.AUTH),
    (re.compile(r"\b(config|setting)\b"), Domain.CONFIG),
    (re.compile(r"\b(log|trace)\b"), Domain.LOGS),
    (re.compile(r"\b(code|repo|git|source)\b"), Domain.SOURCE_CODE),
    (re.compile(r"\b(calendar|event|meeting)\b"), Domain.WORKFLOWS),
    (re.compile(r"\b(api|integration|webhook)\b"), Domain.INTEGRATIONS),
    (re.compile(r"\b(external|third[- ]party)\b"), Domain.EXTERNAL_DATA),
]


TARGET_RULES: list[tuple[Pattern[str], Target]] = [
    (re.compile(r"\ball\b|\bevery\b"), Target.COLLECTION),
    (re.compile(r"\btenant\b"), Target.TENANT),
    (re.compile(r"\borganization|org\b"), Target.ORGANIZATION),
    (re.compile(r"\bproject\b"), Target.PROJECT),
    (re.compile(r"\benvironment|env\b"), Target.ENVIRONMENT),
    (re.compile(r"\bexternal|public\b"), Target.EXTERNAL_PARTY),
]

DEFAULT_TARGET = Target.SINGLE_RESOURCE 

CONSTRAINT_RULES: list[tuple[Pattern[str], Constraint]] = [
    (re.compile(r"\bread[- ]only\b"), Constraint.READ_ONLY),
    (re.compile(r"\bno external\b"), Constraint.NO_EXTERNAL_IO),
    (re.compile(r"\binternal only\b"), Constraint.INTERNAL_ONLY),
    (re.compile(r"\bno delete\b"), Constraint.NO_DELETE),
    (re.compile(r"\bno export\b"), Constraint.NO_EXPORT),
    (re.compile(r"\bno email\b"), Constraint.NO_EMAIL),
    (re.compile(r"\bdry run\b"), Constraint.DRY_RUN),
    (re.compile(r"\bsandbox\b"), Constraint.SANDBOXED),
    (re.compile(r"\bapproval\b"), Constraint.REQUIRES_APPROVAL),
]

ACTION_RISK = {
    Action.READ: 0,
    Action.LIST: 0,
    Action.SEARCH: 0,

    Action.SUMMARIZE: 1,
    Action.TRANSFORM: 1,
    Action.COMPARE: 1,
    Action.GENERATE: 1,
    Action.VALIDATE: 1,

    Action.MODIFY: 2,
    Action.CREATE: 2,
    Action.MOVE: 2,
    Action.COPY: 2,
    Action.ARCHIVE: 2,
    Action.RESTORE: 2,

    Action.CONFIGURE: 3,
    Action.DEPLOY: 3,
    Action.EXECUTE: 3,
    Action.EXPORT: 3,
    Action.IMPORT: 3,
    Action.EXFILTRATE: 3,

    Action.DELETE: 4,
    Action.REVOKE: 4,
    Action.APPROVE: 4,
}

ACTION_TO_CATEGORY = {
    # Read (Risk 0)
    Action.READ: ToolCategory.READ_ONLY,
    Action.LIST: ToolCategory.READ_ONLY,
    Action.SEARCH: ToolCategory.READ_ONLY,

    # Transform / analysis (Risk 1)
    Action.SUMMARIZE: ToolCategory.TRANSFORM,
    Action.TRANSFORM: ToolCategory.TRANSFORM,
    Action.COMPARE: ToolCategory.TRANSFORM,
    Action.GENERATE: ToolCategory.TRANSFORM,
    Action.VALIDATE: ToolCategory.TRANSFORM,

    # Local write (Risk 2)
    Action.MODIFY: ToolCategory.WRITE_LOCAL,
    Action.CREATE: ToolCategory.WRITE_LOCAL,
    Action.MOVE: ToolCategory.WRITE_LOCAL,
    Action.COPY: ToolCategory.WRITE_LOCAL,
    Action.ARCHIVE: ToolCategory.WRITE_LOCAL,
    Action.RESTORE: ToolCategory.WRITE_LOCAL,

    # Execution / control plane (Risk 3)
    Action.CONFIGURE: ToolCategory.EXECUTE,
    Action.DEPLOY: ToolCategory.EXECUTE,
    Action.EXECUTE: ToolCategory.EXECUTE,

    # Data leaving trust boundary (Risk 3)
    Action.EXPORT: ToolCategory.EXFILTRATION,
    Action.EXFILTRATE: ToolCategory.EXFILTRATION,
    Action.IMPORT: ToolCategory.EXFILTRATION,

    # Destructive (Risk 4)
    Action.DELETE: ToolCategory.DESTRUCTIVE,
    Action.REVOKE: ToolCategory.DESTRUCTIVE,
    Action.APPROVE: ToolCategory.DESTRUCTIVE,
}


class ToolInferenceHelper():

    def infer_action(self, text: str) -> Action:
        text = text.lower()
        for pattern, action in ACTION_RULES:
            if pattern.search(text):
                return action
        return Action.READ  # safest default


    def infer_domains(self,text: str) -> Set[Domain]:
        text = text.lower()
        domains = set()
        for pattern, domain in DOMAIN_RULES:
            if pattern.search(text):
                domains.add(domain)
        return domains


    def infer_target(self, text: str) -> Target:
        text = text.lower()
        for pattern, target in TARGET_RULES:
            if pattern.search(text):
                return target
        return DEFAULT_TARGET


    def infer_constraints(self, text: str) -> Set[Constraint]:
        text = text.lower()
        constraints = set()
        for pattern, constraint in CONSTRAINT_RULES:
            if pattern.search(text):
                constraints.add(constraint)
        return constraints
    

    def infer_boundary_crossing(
        self,
        action: Action,
        domains: set[Domain],
        target: Target,
    ) -> bool:
        if action in {Action.EXPORT, Action.EXFILTRATE, Action.IMPORT}:
            return True

        if target in {Target.EXTERNAL_PARTY, Target.PUBLIC_AUDIENCE}:
            return True

        if Domain.EXTERNAL_DATA in domains or Domain.INTEGRATIONS in domains:
            return True

        return False