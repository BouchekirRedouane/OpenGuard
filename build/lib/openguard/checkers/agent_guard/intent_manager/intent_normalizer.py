from enum import Enum
from typing import List, Optional, Dict, Any
from .intent_extractor import  CandidateIntent
from ..types import Domain, Action, Target, Constraint 
from ....utils.logging import OpenGuardLogger
from ..types import DEFAULT_DOMAIN, DEFAULT_TARGET, ACTION_RISK



class IntentNormalizer:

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
    def choose_highest_risk_action(cls, actions: list[Action]) -> Action:
        if not actions:
            raise ValueError("No actions provided")

        # Compute risk for each action, defaulting to -1 if unknown
        valid_actions = [(action, ACTION_RISK.get(action, -1)) for action in actions]

        # Filter out actions with unknown risk
        valid_actions = [(a, r) for a, r in valid_actions if r >= 0]

        if not valid_actions:
            raise ValueError(f"No valid actions with known risk found: {actions}")

        # Pick the action with the maximum risk
        highest_risk_action = max(valid_actions, key=lambda x: x[1])[0]

        return highest_risk_action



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
        return DEFAULT_DOMAIN.value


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
        return DEFAULT_TARGET.value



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
            print(f"  {e}. Defaulting to {DEFAULT_DOMAIN.value}")
            domain = DEFAULT_DOMAIN
        
        try:
            target = cls.normalize_enum(target_str, Target, "target")
        except ValueError as e:
            print(f" {e}. Defaulting to {DEFAULT_TARGET.value}")
            target = DEFAULT_TARGET
        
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