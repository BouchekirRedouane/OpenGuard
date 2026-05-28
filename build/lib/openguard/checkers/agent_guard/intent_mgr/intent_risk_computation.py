from typing import List
from ..types import Domain, Action, Target, Constraint, ACTION_RISK, TARGET_RISK, DOMAIN_RISK


class IntentRiskComputation:
    """Compute risk levels based on domain, action, target, and constraints"""
    
    @classmethod
    def compute(cls, domain: Domain, action: Action, target: Target, constraints: List[Constraint]) -> int:
        """Compute the risk level for an intent"""
        
        # Start with maximum of action, target, and domain risk
        risk = max(
            ACTION_RISK[action],
            TARGET_RISK[target],
            DOMAIN_RISK[domain],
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
            print(" READ_ONLY constraint reduces risk for write operations")
            risk = max(0, risk - 1)
        
        # Ensure risk doesn't go below action risk
        risk = max(risk, ACTION_RISK[action])
        
        # Cap at maximum risk level
        return min(risk, 4)