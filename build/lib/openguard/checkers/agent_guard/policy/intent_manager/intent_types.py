from dataclasses import dataclass
from enum import Enum
from typing import List, Optional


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