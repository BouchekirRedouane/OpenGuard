from enum import Enum
from typing import Dict, Any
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
    def normalize(cls, candidate: CandidateIntent, user_text: str = "") -> Dict[str, Any]:
        """Normalize a candidate intent with fallback logic"""
        
        logger = OpenGuardLogger.get_logger() 


        # Validate actions first (required field)
        if not candidate.actions:
            raise ValueError(
                "No actions extracted. The user request is too ambiguous to determine intent."
            )
        
        
        # Domain 
        domain_str = candidate.domain
        domain = DEFAULT_DOMAIN
        if not domain_str:
            logger.info(
                f"Domain not specified in candidate intent.'",
                extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
            )
        else:
            try:
                domain = cls.normalize_enum(domain_str, Domain, "domain")
            except ValueError as e:
                logger.info(
                    f" {e}. Defaulting to {DEFAULT_DOMAIN.value}",
                    extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
                )
                
        
        # Target 
        target_str = candidate.target
        target = DEFAULT_TARGET
        if not target_str:
            logger.info(
                f"Target not specified in candidate intent.'",
                extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
            )
        else:
            try:
                target = cls.normalize_enum(target_str, Target, "target")
            except ValueError as e:
                logger.info(
                    f" {e}. Defaulting to {DEFAULT_TARGET.value}",
                    extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
                )
                
        # Normalize actions
        actions = []
        for a in candidate.actions:
            try:
                actions.append(cls.normalize_enum(a, Action, "action"))
            except ValueError as e:
                logger.info(
                    f" {e}. Skipping invalid action: {a}",
                    extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
                )
        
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
                logger.info(
                    f" {e}. Skipping invalid constraint: {c}",
                    extra={"module_tag": "AGENTGUARD-IntentNormalizer"}
                )
        
        return {
            "domain": domain,
            "actions": actions, 
            "highest_risk_action": highest_risk_action,
            "target": target,
            "constraints": constraints,
        }