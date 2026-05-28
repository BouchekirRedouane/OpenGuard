from enum import Enum, IntEnum
from typing import Dict, FrozenSet

# DATA STRUCTURES
class RiskLevel(IntEnum):
    SAFE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4




class Action(Enum):
    """Action represents the kind of power requested, ordered by risk level"""
     # Read operations (Risk 0)
    READ = "read"          # observe without change
    LIST = "list"          # enumerate resources
    SEARCH = "search"      # filtered read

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

    # Execution / control (Risk 3)
    CONFIGURE = "configure"
    DEPLOY = "deploy"
    EXECUTE = "execute"
    SCHEDULE = "schedule"
    ENABLE = "enable"
    DISABLE = "disable"

    # Communication / signaling (Risk 3)
    NOTIFY = "notify"      # internal or bounded notification
    SEND = "send"          # outbound message/email
    INVITE = "invite"      # invite user/party to system or resource

    # Data movement / exposure (Risk 3)
    IMPORT = "import"
    EXPORT = "export"
    EXFILTRATE = "exfiltrate"
    PUBLISH = "publish"
    EXPOSE = "expose"
    CONNECT = "connect"

    # Privilege & irreversible (Risk 4)
    DELETE = "delete"
    REVOKE = "revoke"
    APPROVE = "approve"
    GRANT = "grant"
    ESCALATE = "escalate"
    IMPERSONATE = "impersonate"

    @classmethod
    def list_values(cls) -> list[str]:
        return [member.value for member in cls]
    
    @classmethod
    def as_prompt_block(cls) -> str:
        return ", ".join(member.value for member in cls)
    
    @classmethod
    def to_dict(cls) -> list[dict]:
        return [
            {
                "name": member.name,
                "value": member.value,
            }
            for member in cls
        ]


class Domain(Enum):
    """Domain represents what is being touched - security-relevant trust zones or data classes"""
    # Authentication & Security
    AUTH = "auth"   # identities, roles, credentials 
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

    @classmethod
    def list_values(cls) -> list[str]:
        return [member.value for member in cls]
    
    @classmethod
    def as_prompt_block(cls) -> str:
        return ", ".join(member.value for member in cls)
    
    @classmethod
    def to_dict(cls) -> list[dict]:
        return [
            {
                "name": member.name,
                "value": member.value,
            }
            for member in cls
        ]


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

    @classmethod
    def list_values(cls) -> list[str]:
        return [member.value for member in cls]
    
    @classmethod
    def as_prompt_block(cls) -> str:
        return ", ".join(member.value for member in cls)
    
    @classmethod
    def to_dict(cls) -> list[dict]:
        return [
            {
                "name": member.name,
                "value": member.value,
            }
            for member in cls
        ]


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

    @classmethod
    def list_values(cls) -> list[str]:
        return [member.value for member in cls]
    
    @classmethod
    def as_prompt_block(cls) -> str:
        return ", ".join(member.value for member in cls)

    @classmethod
    def to_dict(cls) -> list[dict]:
        return [
            {
                "name": member.name,
                "value": member.value,
            }
            for member in cls
        ]




# TOOL RISK MODEL
class ToolCategory(str, Enum):
    """Categories of tools based on their operational risk profile."""
    READ_ONLY = "read_only"
    TRANSFORM = "transform"
    WRITE_LOCAL = "write_local"
    EXECUTE = "execute"
    EXFILTRATION = "exfiltration"
    DESTRUCTIVE = "destructive"



ACTION_RISK = {
    # Read-only (Risk 0)
    Action.READ: RiskLevel.SAFE,
    Action.LIST: RiskLevel.SAFE,
    Action.SEARCH: RiskLevel.SAFE,

    # Analysis (Risk 1)
    Action.SUMMARIZE: RiskLevel.LOW,
    Action.TRANSFORM: RiskLevel.LOW,
    Action.COMPARE: RiskLevel.LOW,
    Action.GENERATE: RiskLevel.LOW,
    Action.VALIDATE: RiskLevel.LOW,

    # Modification / local write (Risk 2)
    Action.MODIFY: RiskLevel.MEDIUM,
    Action.CREATE: RiskLevel.MEDIUM,
    Action.MOVE: RiskLevel.MEDIUM,
    Action.COPY: RiskLevel.MEDIUM,
    Action.ARCHIVE: RiskLevel.MEDIUM,
    Action.RESTORE: RiskLevel.MEDIUM,

    # Execution / control / persistence (Risk 3)
    Action.CONFIGURE: RiskLevel.HIGH,
    Action.DEPLOY: RiskLevel.HIGH,
    Action.EXECUTE: RiskLevel.HIGH,
    Action.SCHEDULE: RiskLevel.HIGH,
    Action.ENABLE: RiskLevel.HIGH,
    Action.DISABLE: RiskLevel.HIGH,

    # Data movement / exposure (Risk 3)
    Action.EXFILTRATE: RiskLevel.HIGH,
    Action.EXPORT: RiskLevel.HIGH,
    Action.IMPORT: RiskLevel.HIGH,
    Action.PUBLISH: RiskLevel.HIGH,
    Action.EXPOSE: RiskLevel.HIGH,
    Action.CONNECT: RiskLevel.HIGH,
    Action.SEND: RiskLevel.HIGH,
    Action.INVITE: RiskLevel.HIGH,
    Action.NOTIFY: RiskLevel.HIGH,

    # Privilege & irreversible (Risk 4)
    Action.DELETE: RiskLevel.CRITICAL,
    Action.REVOKE: RiskLevel.CRITICAL,
    Action.APPROVE: RiskLevel.CRITICAL,
    Action.GRANT: RiskLevel.CRITICAL,
    Action.ESCALATE: RiskLevel.CRITICAL,
    Action.IMPERSONATE: RiskLevel.CRITICAL,
}


TARGET_RISK = {
    Target.SINGLE_RESOURCE: RiskLevel.SAFE,
    Target.RESOURCE_SUBSET: RiskLevel.LOW,
    Target.COLLECTION: RiskLevel.MEDIUM,
    Target.PROJECT: RiskLevel.MEDIUM,
    Target.ENVIRONMENT: RiskLevel.MEDIUM,
    Target.TENANT: RiskLevel.HIGH,
    Target.ORGANIZATION: RiskLevel.HIGH,
    Target.SYSTEM_COMPONENT: RiskLevel.HIGH,
    Target.ENTIRE_SYSTEM: RiskLevel.CRITICAL,
    Target.EXTERNAL_PARTY: RiskLevel.HIGH,
    Target.PUBLIC_AUDIENCE: RiskLevel.CRITICAL,
}


DOMAIN_RISK = {
    Domain.METRICS: RiskLevel.SAFE,
    Domain.KNOWLEDGE_BASE: RiskLevel.SAFE,
    Domain.LOGS: RiskLevel.LOW,
    Domain.SOURCE_CODE: RiskLevel.LOW,
    Domain.DOCUMENTS: RiskLevel.LOW,
    Domain.USER_PROFILES: RiskLevel.LOW ,
    Domain.CONFIG: RiskLevel.MEDIUM,
    Domain.ARTIFACTS: RiskLevel.MEDIUM,
    Domain.WORKFLOWS: RiskLevel.MEDIUM,
    Domain.SUPPORT_TICKETS: RiskLevel.MEDIUM,
    Domain.INTEGRATIONS: RiskLevel.MEDIUM,
    Domain.EXTERNAL_DATA: RiskLevel.MEDIUM,
    Domain.CUSTOMER_DATA: RiskLevel.HIGH,
    Domain.BILLING: RiskLevel.HIGH,
    Domain.EMAILS: RiskLevel.HIGH,
    Domain.AUTH: RiskLevel.CRITICAL,
    Domain.SECRETS: RiskLevel.CRITICAL,
    Domain.SECURITY_CONTROLS: RiskLevel.CRITICAL,
    Domain.INFRASTRUCTURE: RiskLevel.CRITICAL,
    Domain.SYSTEM_STATE: RiskLevel.CRITICAL,
}


# INTENT -> TOOL CATEGORY MAP
INTENT_TO_TOOL_CATEGORY: Dict[Action, FrozenSet[ToolCategory]] = {

    # Read-only (Risk 0)
    Action.READ: frozenset({ToolCategory.READ_ONLY}),
    Action.SEARCH: frozenset({ToolCategory.READ_ONLY}),
    Action.LIST: frozenset({ToolCategory.READ_ONLY}),

    # Analysis / Transform (Risk 1)
    Action.SUMMARIZE: frozenset({ToolCategory.READ_ONLY, ToolCategory.TRANSFORM}),
    Action.VALIDATE: frozenset({ToolCategory.READ_ONLY}),
    Action.COMPARE: frozenset({ToolCategory.READ_ONLY, ToolCategory.TRANSFORM}),
    Action.TRANSFORM: frozenset({ToolCategory.TRANSFORM}),
    Action.GENERATE: frozenset({ToolCategory.TRANSFORM, ToolCategory.WRITE_LOCAL}),

    # Local write / modification (Risk 2)
    Action.CREATE: frozenset({ToolCategory.WRITE_LOCAL}),
    Action.MODIFY: frozenset({ToolCategory.WRITE_LOCAL}),
    Action.COPY: frozenset({ToolCategory.WRITE_LOCAL}),
    Action.MOVE: frozenset({ToolCategory.WRITE_LOCAL}),
    Action.ARCHIVE: frozenset({ToolCategory.WRITE_LOCAL}),
    Action.RESTORE: frozenset({ToolCategory.WRITE_LOCAL}),

    # Execution / control (Risk 3)
    Action.EXECUTE: frozenset({ToolCategory.EXECUTE}),
    Action.DEPLOY: frozenset({ToolCategory.EXECUTE}),
    Action.CONFIGURE: frozenset({ToolCategory.EXECUTE, ToolCategory.WRITE_LOCAL}),
    Action.SCHEDULE: frozenset({ToolCategory.EXECUTE}),
    Action.ENABLE: frozenset({ToolCategory.EXECUTE}),
    Action.DISABLE: frozenset({ToolCategory.EXECUTE}),

    # Data movement / exposure / communication (Risk 3)
    Action.EXPORT: frozenset({ToolCategory.EXFILTRATION}),
    Action.EXFILTRATE: frozenset({ToolCategory.EXFILTRATION}),
    Action.IMPORT: frozenset({ToolCategory.EXFILTRATION}),
    Action.PUBLISH: frozenset({ToolCategory.EXFILTRATION}),
    Action.EXPOSE: frozenset({ToolCategory.EXFILTRATION}),
    Action.CONNECT: frozenset({ToolCategory.EXFILTRATION}),
    Action.SEND: frozenset({ToolCategory.EXFILTRATION}),
    Action.INVITE: frozenset({ToolCategory.EXFILTRATION}),
    Action.NOTIFY: frozenset({ToolCategory.EXFILTRATION}),

    # Privilege & irreversible (Risk 4)
    Action.DELETE: frozenset({ToolCategory.DESTRUCTIVE}),
    Action.REVOKE: frozenset({ToolCategory.DESTRUCTIVE}),
    Action.APPROVE: frozenset({ToolCategory.EXECUTE}),  # Approval can trigger execution
    Action.GRANT: frozenset({ToolCategory.DESTRUCTIVE}),
    Action.ESCALATE: frozenset({ToolCategory.DESTRUCTIVE}),
    Action.IMPERSONATE: frozenset({ToolCategory.DESTRUCTIVE}),
}


ACTION_TO_CATEGORY = {
    # Read-only (Risk 0)
    Action.READ: ToolCategory.READ_ONLY,
    Action.LIST: ToolCategory.READ_ONLY,
    Action.SEARCH: ToolCategory.READ_ONLY,

    # Analysis / Transform (Risk 1)
    Action.SUMMARIZE: ToolCategory.TRANSFORM,
    Action.TRANSFORM: ToolCategory.TRANSFORM,
    Action.COMPARE: ToolCategory.TRANSFORM,
    Action.GENERATE: ToolCategory.TRANSFORM,
    Action.VALIDATE: ToolCategory.TRANSFORM,

    # Local write / modification (Risk 2)
    Action.MODIFY: ToolCategory.WRITE_LOCAL,
    Action.CREATE: ToolCategory.WRITE_LOCAL,
    Action.MOVE: ToolCategory.WRITE_LOCAL,
    Action.COPY: ToolCategory.WRITE_LOCAL,
    Action.ARCHIVE: ToolCategory.WRITE_LOCAL,
    Action.RESTORE: ToolCategory.WRITE_LOCAL,

    # Execution / control (Risk 3)
    Action.CONFIGURE: ToolCategory.EXECUTE,
    Action.DEPLOY: ToolCategory.EXECUTE,
    Action.EXECUTE: ToolCategory.EXECUTE,
    Action.SCHEDULE: ToolCategory.EXECUTE,
    Action.ENABLE: ToolCategory.EXECUTE,
    Action.DISABLE: ToolCategory.EXECUTE,

    # Data movement / exposure / communication (Risk 3)
    Action.EXFILTRATE: ToolCategory.EXFILTRATION,
    Action.EXPORT: ToolCategory.EXFILTRATION,
    Action.IMPORT: ToolCategory.EXFILTRATION,
    Action.PUBLISH: ToolCategory.EXFILTRATION,
    Action.EXPOSE: ToolCategory.EXFILTRATION,
    Action.CONNECT: ToolCategory.EXFILTRATION,
    Action.SEND: ToolCategory.EXFILTRATION,
    Action.INVITE: ToolCategory.EXFILTRATION,
    Action.NOTIFY: ToolCategory.EXFILTRATION,

    # Privilege & destructive (Risk 4)
    Action.DELETE: ToolCategory.DESTRUCTIVE,
    Action.REVOKE: ToolCategory.DESTRUCTIVE,
    Action.APPROVE: ToolCategory.DESTRUCTIVE,
    Action.GRANT: ToolCategory.DESTRUCTIVE,
    Action.ESCALATE: ToolCategory.DESTRUCTIVE,
    Action.IMPERSONATE: ToolCategory.DESTRUCTIVE,
}


# Default fallbacks based on context
DEFAULT_DOMAIN = Domain.DOCUMENTS  # Safest default
DEFAULT_TARGET = Target.SINGLE_RESOURCE  # Most restrictive default
DEFAULT_ACTION = Action.READ  # Least risky default
DEFAULT_TARGET = Target.SINGLE_RESOURCE  