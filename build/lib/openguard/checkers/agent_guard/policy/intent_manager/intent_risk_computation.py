from typing import List
from .intent_types import Domain, Action, Target, Constraint 


class RiskEngine:
    """Compute risk levels based on domain, action, target, and constraints"""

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
        Action.EXFILTRATE: 3,
        Action.IMPORT: 3,
        Action.EXPORT: 3,
        Action.DELETE: 4,
        Action.REVOKE: 4,
        Action.APPROVE: 4,
    }

    TARGET_RISK = {
        Target.SINGLE_RESOURCE: 0,
        Target.RESOURCE_SUBSET: 1,
        Target.COLLECTION: 2,
        Target.PROJECT: 2,
        Target.ENVIRONMENT: 2,
        Target.TENANT: 3,
        Target.ORGANIZATION: 3,
        Target.SYSTEM_COMPONENT: 3,
        Target.ENTIRE_SYSTEM: 4,
        Target.EXTERNAL_PARTY: 3,
        Target.PUBLIC_AUDIENCE: 4,
    }

    DOMAIN_RISK = {
        Domain.METRICS: 0,
        Domain.KNOWLEDGE_BASE: 0,
        Domain.LOGS: 1,
        Domain.SOURCE_CODE: 1,
        Domain.DOCUMENTS: 1,
        Domain.USER_PROFILES: 1,
        Domain.CONFIG: 2,
        Domain.ARTIFACTS: 2,
        Domain.WORKFLOWS: 2,
        Domain.SUPPORT_TICKETS: 2,
        Domain.INTEGRATIONS: 2,
        Domain.EXTERNAL_DATA: 2,
        Domain.CUSTOMER_DATA: 3,
        Domain.BILLING: 3,
        Domain.EMAILS: 3,
        Domain.AUTH: 4,
        Domain.SECRETS: 4,
        Domain.SECURITY_CONTROLS: 4,
        Domain.INFRASTRUCTURE: 4,
        Domain.SYSTEM_STATE: 4,
    }

    @classmethod
    def compute(cls, domain: Domain, action: Action, target: Target, constraints: List[Constraint]) -> int:
        """Compute the risk level for an intent"""
        
        # Start with maximum of action, target, and domain risk
        risk = max(
            cls.ACTION_RISK[action],
            cls.TARGET_RISK[target],
            cls.DOMAIN_RISK[domain],
        )

        # Validate constraint conflicts
        if Constraint.NO_EXTERNAL_IO in constraints and target in {
            Target.EXTERNAL_PARTY,
            Target.PUBLIC_AUDIENCE,
        }:
            raise ValueError(
                f"Constraint conflict: {Constraint.NO_EXTERNAL_IO.value} "
                f"conflicts with target {target.value}"
            )
        
        # Apply constraint modifiers
        if Constraint.DRY_RUN in constraints:
            risk = max(0, risk - 1)
        
        if Constraint.READ_ONLY in constraints and action in {
            Action.MODIFY, Action.CREATE, Action.DELETE
        }:
            print("⚠️  READ_ONLY constraint reduces risk for write operations")
            risk = max(0, risk - 1)
        
        # Ensure risk doesn't go below action risk
        risk = max(risk, cls.ACTION_RISK[action])
        
        # Cap at maximum risk level
        return min(risk, 4)