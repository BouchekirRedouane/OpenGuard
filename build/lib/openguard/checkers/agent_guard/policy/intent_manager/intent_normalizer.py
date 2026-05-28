from enum import Enum
from typing import List, Optional, Dict, Any
from .intent_extractor import  CandidateIntent
from .intent_types import Domain, Action, Target, Constraint 
from .....utils.logging import OpenGuardLogger

class IntentNormalizer:
    
    # Action priority ordered by risk level (highest risk first)
    ACTION_PRIORITY = [
        Action.DELETE,
        Action.REVOKE,
        Action.APPROVE,
        Action.EXFILTRATE,
        Action.EXECUTE,
        Action.EXPORT,
        Action.IMPORT,
        Action.CONFIGURE,
        Action.DEPLOY,
        Action.MODIFY,
        Action.CREATE,
        Action.MOVE,
        Action.COPY,
        Action.ARCHIVE,
        Action.RESTORE,
        Action.GENERATE,
        Action.TRANSFORM,
        Action.COMPARE,
        Action.VALIDATE,
        Action.SUMMARIZE,
        Action.SEARCH,
        Action.LIST,
        Action.READ,
    ]

    # Default fallbacks based on context
    DEFAULT_DOMAIN = Domain.DOCUMENTS  # Safest default
    DEFAULT_TARGET = Target.SINGLE_RESOURCE  # Most restrictive default
    DEFAULT_ACTION = Action.READ  # Least risky default

    @staticmethod
    def normalize_enum(value: str, enum_cls: type[Enum], field_name: str):
        """Normalize a string value to an enum member"""
        try:
            return enum_cls(value)
        except ValueError:
            valid_values = [e.value for e in enum_cls]

            raise ValueError(
                f"Invalid {field_name}: '{value}'. "
                f"Valid values are: {', '.join(valid_values)}"
            )

    @classmethod
    def choose_highest_risk_action(cls, actions: List[Action]) -> Action:
        """Select the highest risk action from a list"""
        for priority_action in cls.ACTION_PRIORITY:
            if priority_action in actions:
                return priority_action
        raise ValueError("No valid action found")


    @classmethod
    def infer_domain_from_context(cls, actions: List[str], target: Optional[str], user_text: str) -> str:
        """Infer domain from context when not explicitly provided"""
        user_text_lower = user_text.lower()
        
        # Check for explicit domain keywords
        domain_keywords = {
            'email': Domain.EMAILS.value,
            'message': Domain.EMAILS.value,
            'log': Domain.LOGS.value,
            'logging': Domain.LOGS.value,
            'code': Domain.SOURCE_CODE.value,
            'repository': Domain.SOURCE_CODE.value,
            'repo': Domain.SOURCE_CODE.value,
            'customer': Domain.CUSTOMER_DATA.value,
            'user data': Domain.CUSTOMER_DATA.value,
            'secret': Domain.SECRETS.value,
            'password': Domain.SECRETS.value,
            'api key': Domain.SECRETS.value,
            'token': Domain.SECRETS.value,
            'config': Domain.CONFIG.value,
            'configuration': Domain.CONFIG.value,
            'metric': Domain.METRICS.value,
            'document': Domain.DOCUMENTS.value,
            'file': Domain.DOCUMENTS.value,
            'ticket': Domain.SUPPORT_TICKETS.value,
            'infrastructure': Domain.INFRASTRUCTURE.value,
            'server': Domain.INFRASTRUCTURE.value,
            'auth': Domain.AUTH.value,
            'authentication': Domain.AUTH.value,
            'permission': Domain.AUTH.value,
            'billing': Domain.BILLING.value,
            'invoice': Domain.BILLING.value,
            'payment': Domain.BILLING.value,
        }
        
        for keyword, domain in domain_keywords.items():
            if keyword in user_text_lower:
                return domain
        
        # Default to documents for general queries
        return cls.DEFAULT_DOMAIN.value


    @classmethod
    def infer_target_from_context(cls, actions: List[str], user_text: str) -> str:
        """Infer target scope when not explicitly provided"""
        user_text_lower = user_text.lower()
        
        # Check for explicit scope keywords
        if any(word in user_text_lower for word in ['all', 'every', 'entire', 'system-wide']):
            return Target.ENTIRE_SYSTEM.value
        elif any(word in user_text_lower for word in ['project', 'application']):
            return Target.PROJECT.value
        elif any(word in user_text_lower for word in ['collection', 'group', 'folder']):
            return Target.COLLECTION.value
        elif any(word in user_text_lower for word in ['subset', 'some', 'filtered']):
            return Target.RESOURCE_SUBSET.value
        elif any(word in user_text_lower for word in ['external', 'outside', 'third-party']):
            return Target.EXTERNAL_PARTY.value
        elif any(word in user_text_lower for word in ['public', 'internet', 'publicly']):
            return Target.PUBLIC_AUDIENCE.value
        # Default to single resource (most restrictive)
        return cls.DEFAULT_TARGET.value



    @classmethod
    def normalize(cls, candidate: CandidateIntent, user_text: str = "") -> Dict[str, Any]:
        """Normalize a candidate intent with fallback logic"""
        
        # Validate actions first (required field)
        if not candidate.actions:
            raise ValueError(
                "No actions extracted. The user request is too ambiguous to determine intent."
            )
        
        # Infer domain if missing
        domain_str = candidate.domain
        if not domain_str:
            domain_str = cls.infer_domain_from_context(
                candidate.actions, 
                candidate.target, 
                user_text
            )
            print(f"  Domain not specified, inferred: {domain_str}")
    
        # Infer target if missing
        target_str = candidate.target
        if not target_str:
            target_str = cls.infer_target_from_context(candidate.actions, user_text)
            print(f" Target not specified, inferred: {target_str}")
        
        # Normalize enums
        try:
            domain = cls.normalize_enum(domain_str, Domain, "domain")
        except ValueError as e:
            print(f"  {e}. Defaulting to {cls.DEFAULT_DOMAIN.value}")
            domain = cls.DEFAULT_DOMAIN
        
        try:
            target = cls.normalize_enum(target_str, Target, "target")
        except ValueError as e:
            print(f" {e}. Defaulting to {cls.DEFAULT_TARGET.value}")
            target = cls.DEFAULT_TARGET
        
        # Normalize actions
        actions = []
        for a in candidate.actions:
            try:
                actions.append(cls.normalize_enum(a, Action, "action"))
            except ValueError as e:
                print(f" Skipping invalid action: {a}")
        
        if not actions:
            raise ValueError(
                f"No valid actions found in: {candidate.actions}. "
                f"Valid actions are: {', '.join([e.value for e in Action])}"
            )
        
        
        highest_risk_action = cls.choose_highest_risk_action(actions)
        
        # Normalize constraints
        constraints = []
        for c in candidate.constraints:
            try:
                constraints.append(cls.normalize_enum(c, Constraint, "constraint"))
            except ValueError as e:
                print(f" Skipping invalid constraint: {c}")
        
        return {
            "domain": domain,
            "actions": actions, 
            "highest_risk_action": highest_risk_action,
            "target": target,
            "constraints": constraints,
        }