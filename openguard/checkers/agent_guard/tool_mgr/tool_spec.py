

from dataclasses import dataclass
from typing import Dict, FrozenSet, Any
from ..types import Domain, Action, ToolCategory
from ....utils.logging import OpenGuardLogger

@dataclass(frozen=True)
class ParameterSpec:
    """Specification for a tool parameter."""
    type: str
    description: str
    required: bool
    default: Any = None


@dataclass(frozen=True)
class ToolSpec:
    """
    Specification for a tool including its risk profile.
    
    Attributes:
        name: Unique identifier for the tool
        category: Risk category of the tool
        risk_ceiling: Maximum risk level this tool can handle (0-5)
        boundary_crossing: Whether this tool crosses security boundaries
        description: Optional human-readable description
        domains: Optional set of domains this tool applies to
    """
    name: str
    description: str
    full_docstring: str
    parameters: Dict[str, ParameterSpec]
    dependencies: list[str]
    
    return_type: str
    category: ToolCategory
    risk_ceiling: int
    boundary_crossing: bool
    action : FrozenSet[Action] = frozenset() 
    domains: FrozenSet[Domain] = frozenset()
    
    def __post_init__(self):
        """Validate tool specification on creation."""
        logger = OpenGuardLogger.get_logger()
        if not self.name:
            logger.error(
                f"Tool name cannot be empty",
                extra={"module_tag": "AGENTGUARD-ToolSpec"}
            )
            raise ValueError("Tool name cannot be empty")
        if not 0 <= self.risk_ceiling <= 5:
            logger.error(
                f"Risk ceiling must be 0-5, got {self.risk_ceiling}",
                extra={"module_tag": "AGENTGUARD-ToolSpec"}
            )
            raise ValueError(f"Risk ceiling must be 0-5, got {self.risk_ceiling}")
        if not isinstance(self.category, ToolCategory):
            logger.error(
                f"Category must be ToolCategory, got {type(self.category)}",
                extra={"module_tag": "AGENTGUARD-ToolSpec"}
            )
            raise TypeError(f"Category must be ToolCategory, got {type(self.category)}")
        if not isinstance(self.parameters, dict):
            logger.error(
                f"Parameters must be a dictionary, got {type(self.parameters)}",
                extra={"module_tag": "AGENTGUARD-ToolSpec"}
            )
            raise TypeError(f"Parameters must be a dictionary, got {type(self.parameters)}")
        # Validate all parameters are ParameterSpec instances
        for param_name, param_spec in self.parameters.items():
            if not isinstance(param_spec, ParameterSpec):
                logger.error(
                f"Parameter '{param_name}' must be ParameterSpec, got {type(param_spec)}",
                    extra={"module_tag": "AGENTGUARD-ToolSpec"}
                )
                raise TypeError(f"Parameter '{param_name}' must be ParameterSpec, got {type(param_spec)}")


@dataclass(frozen=True)
class UserToolSpec:
    """
    Specification for a tool including its risk profile.
    
    Attributes:
        name: Unique identifier for the tool
        category: Risk category of the tool
        risk_ceiling: Maximum risk level this tool can handle (0-5)
        boundary_crossing: Whether this tool crosses security boundaries
        description: Optional human-readable description
        domains: Optional set of domains this tool applies to
    """
    name: str
    description: str
    full_docstring: str
    parameters: Dict[str, ParameterSpec]
    dependencies: list[str]
    return_type: str


