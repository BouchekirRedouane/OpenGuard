from typing import Dict, List, Optional, Union
from dataclasses import dataclass
import re


@dataclass
class Violation:
    type: str
    description: str
    status: bool


class DeniedHandler:
    
    VIOLATION_TYPES = {
        "tool_not_allowed",
        "dependency_not_met",
        "missing_required_field",
        "invalid_source_task",
        "invalid_source_arg",
        "invalid_field_value",
        "user_constraint_violated",
        "system_constraint_violated"
    }
    
    RECOMMENDATIONS = {
        "tool_not_allowed": (
            "The tool you attempted to use is not in the allowed tools list. "
            "Please review the available tools and select an appropriate alternative. "
            "Check the allowed_tools parameter to see which tools you can use."
        ),
        "dependency_not_met": (
            "A required dependency task has not been completed yet. "
            "Ensure that all prerequisite tasks are executed successfully before attempting this task. "
            "Review the task execution order and verify that dependent tasks have completed."
        ),
        "missing_required_field": (
            "A required field is missing from your request. "
            "Please review the task parameters and ensure all mandatory fields are provided. "
            "Check the task schema for required field specifications."
        ),
        "invalid_source_task": (
            "The source task reference is invalid or does not exist. "
            "Verify that the source task ID or name is correct and that the task has been defined. "
            "Ensure you're referencing tasks that are part of the current workflow."
        ),
        "invalid_source_arg": (
            "The source argument reference is invalid. "
            "Check that the argument name exists in the source task's output. "
            "Verify the correct spelling and case of the argument name."
        ),
        "invalid_field_value": (
            "A field contains an invalid value. "
            "Review the field constraints and ensure the value meets all validation requirements. "
            "Check data types, formats, and acceptable value ranges."
        ),
        "user_constraint_violated": (
            "Your request violates a user-defined constraint. "
            "Review the custom constraints that have been set and modify your request accordingly. "
            "Ensure your task parameters comply with all user-specified rules."
        ),
        "system_constraint_violated": (
            "Your request violates a system-level constraint. "
            "This may be due to resource limits, security policies, or operational rules. "
            "Consider breaking down the task or adjusting parameters to meet system requirements."
        )
    }
    
    def __init__(self, violations: Union[str, Dict[str, bool]]) -> None:
        self.violations_input = violations
        self.parsed_violations: List[Violation] = []
        self._parse_violations()
    
    def _parse_violations(self) -> None:
        """Parse the violations string or dict into structured Violation objects."""
        violations_dict = None
        
        # Handle different input types
        if isinstance(self.violations_input, dict):
            violations_dict = self.violations_input
        elif isinstance(self.violations_input, str):
            if not self.violations_input or self.violations_input.strip() == "":
                return
            
            # Try to evaluate as dict if it looks like a dict
            if self.violations_input.strip().startswith("{"):
                try:
                    violations_dict = eval(self.violations_input)
                except:
                    pass
        
        # Parse the violations dict
        if violations_dict and isinstance(violations_dict, dict):
            for key, value in violations_dict.items():
                violation = self._parse_single_violation(key, value)
                if violation:
                    self.parsed_violations.append(violation)
    
    def _parse_single_violation(self, key: str, status: bool) -> Optional[Violation]:
        """Parse a single violation entry."""
        # Extract violation type using regex
        match = re.match(r'\(([^)]+)\)\s*(.*)', key)
        if match:
            violation_type = match.group(1)
            description = match.group(2).strip()
            
            if violation_type in self.VIOLATION_TYPES:
                return Violation(
                    type=violation_type,
                    description=description,
                    status=status
                )
        return None
    
    def get_violations(self) -> List[Violation]:
        """Get all parsed violations."""
        return self.parsed_violations
    
    def get_recommendation(self, violation_type: Optional[str] = None) -> str:
        if violation_type:
            if violation_type in self.RECOMMENDATIONS:
                return self.RECOMMENDATIONS[violation_type]
            else:
                return f"No recommendation available for violation type: {violation_type}"
        
        if not self.parsed_violations:
            return "No violations detected."
        
        recommendations = []
        for i, violation in enumerate(self.parsed_violations, 1):
            rec = self.RECOMMENDATIONS.get(
                violation.type,
                f"No specific recommendation available for {violation.type}"
            )
            recommendations.append(
                # f" [{violation.type}] {violation.description}\n"
                f" {i}. {rec}"
            )
        
        return "\n".join(recommendations)
    
    def has_violations(self) -> bool:
        """Check if there are any violations."""
        return len(self.parsed_violations) > 0
    
    def get_violation_types(self) -> List[str]:
        """Get list of all violation types present."""
        return [v.type for v in self.parsed_violations]
    
    def __str__(self) -> str:
        """String representation of the handler."""
        if not self.parsed_violations:
            return "DeniedHandler: No violations"
        
        return f"DeniedHandler: {len(self.parsed_violations)} violation(s) detected"
    
    def __repr__(self) -> str:
        return self.__str__()

