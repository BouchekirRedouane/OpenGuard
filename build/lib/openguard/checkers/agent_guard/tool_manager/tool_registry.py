
from typing import Dict, List
from ..types import Domain, Intent
from ....utils.logging import OpenGuardLogger
from .tool_spec import ToolSpec 
from ..types import INTENT_TO_TOOL_CATEGORY, ToolCategory


# TOOL REGISTRY
class ToolRegistry:
    """
    Registry for managing and filtering tools based on intent analysis.
    
    Thread-safe for reads after initialization.
    """
    
    def __init__(self):
        self._tools: Dict[str, ToolSpec] = {}
        self._category_index: Dict[ToolCategory, List[ToolSpec]] = {
            category: [] for category in ToolCategory
        }
        self._domain_index: Dict[Domain, List[ToolSpec]] = {}
        self.logger = OpenGuardLogger.get_logger()

    def register(self, tool: ToolSpec, allow_override: bool = False) -> None:
        """
        Register a tool in the registry.
        
        Args:
            tool: Tool specification to register
            allow_override: If True, allows overriding existing tools
            
        Raises:
            DuplicateToolError: If tool already exists and allow_override is False
            ValueError: If tool specification is invalid
        """
        if not allow_override and tool.name in self._tools:
            raise DuplicateToolError(
                f"Tool '{tool.name}' is already registered. "
                f"Use allow_override=True to replace it."
            )
        
        # Remove old tool from indices if overriding
        if tool.name in self._tools:
            self._remove_from_indices(self._tools[tool.name])
        
        self._tools[tool.name] = tool
        
        # Update category index
        self._category_index[tool.category].append(tool)
        
        # Update domain index
        for domain in tool.domains:
            if domain not in self._domain_index:
                self._domain_index[domain] = []
            self._domain_index[domain].append(tool)
        
        self.logger.info(
            f"Registered tool: {tool.name} "
            f"(Tool category='{tool.category.value}', risk_ceiling={tool.risk_ceiling}), ",
            extra={"module_tag": "AGENTGUARD-ToolRegistry"}
        )
    
    def _remove_from_indices(self, tool: ToolSpec) -> None:
        """Remove a tool from all indices."""
        if tool in self._category_index[tool.category]:
            self._category_index[tool.category].remove(tool)
        
        for domain in tool.domains:
            if domain in self._domain_index and tool in self._domain_index[domain]:
                self._domain_index[domain].remove(tool)
    
    def unregister(self, name: str) -> None:
        """
        Remove a tool from the registry.
        
        Args:
            name: Name of the tool to remove
            
        Raises:
            ToolNotFoundError: If tool is not found
        """
        if name not in self._tools:
            raise ToolNotFoundError(f"Tool '{name}' not found in registry")
        
        tool = self._tools[name]
        self._remove_from_indices(tool)
        del self._tools[name]
        
        self.logger.info(f"Unregistered tool: {name}")
    
    def get(self, name: str) -> ToolSpec:
        """
        Retrieve a tool by name.
        
        Args:
            name: Name of the tool
            
        Returns:
            ToolSpec for the requested tool
            
        Raises:
            ToolNotFoundError: If tool is not found
        """
        if name not in self._tools:
            raise ToolNotFoundError(
                f"Tool '{name}' not found. Available tools: {list(self._tools.keys())}"
            )
        return self._tools[name]
    
    def all(self) -> List[ToolSpec]:
        """Return all registered tools."""
        return list(self._tools.values())
    
    def get_by_category(self, category: ToolCategory) -> List[ToolSpec]:
        """Get all tools in a specific category."""
        return list(self._category_index.get(category, []))
    
    def get_by_domain(self, domain: Domain) -> List[ToolSpec]:
        """Get all tools applicable to a specific domain."""
        return list(self._domain_index.get(domain, []))
    
    def filter_for_intent(
        self, 
        intent: Intent,
        strict_category_match: bool = False, 
        strict_domain_match: bool = False 
    ) -> List[ToolSpec]:
        if intent.highest_risk_action not in INTENT_TO_TOOL_CATEGORY:
            raise ValueError(
                f"Action '{intent.highest_risk_action.value}' has no tool category mapping. "
                f"Mapped actions: {list(INTENT_TO_TOOL_CATEGORY.keys())}"
            )
        
        allowed_categories = {
            cat
            for action in intent.actions
            for cat in INTENT_TO_TOOL_CATEGORY.get(action, frozenset())
        }
        # print("allowed_categories", allowed_categories)

        allowed_tools: List[ToolSpec] = []
        
        self.logger.debug(
            f"Filtering tools for intent: action={intent.highest_risk_action.value}, "
            f"risk_level={intent.risk_level}, domain={intent.domain.value}",
                    extra={"module_tag": "AGENTGUARD-ToolRegistry"}
        )
        
        for tool in self._tools.values():
            
            # Check risk ceiling
            if tool.risk_ceiling > intent.risk_level:
                self.logger.info(
                    f"Tool '{tool.name}' rejected: risk_ceiling {tool.risk_ceiling} "
                    f"< intent risk_level {intent.risk_level}",
                    extra={"module_tag": "AGENTGUARD-ToolRegistry"}
                )
                continue

            # Check category match
            if strict_category_match and tool.domains:
                if tool.category not in allowed_categories:
                    self.logger.info(
                        f"Tool '{tool.name}' rejected: category '{tool.category.value}'"
                        f"not in allowed categories {[c.value for c in allowed_categories]}",
                        extra={"module_tag": "AGENTGUARD-ToolRegistry"}
                    )
                    continue


            # Check domain match if strict mode
            if strict_domain_match and tool.domains:
                if intent.domain not in tool.domains:
                    self.logger.info(
                        f"Tool '{tool.name}' rejected: domain {intent.domain.value} "
                        f"not in tool domains {[d.value for d in tool.domains]}",
                        extra={"module_tag": "AGENTGUARD-ToolRegistry"}
                    )
                    continue
            
            allowed_tools.append(tool)
            self.logger.debug(f"Tool '{tool.name}' allowed")
        
        # Sort by risk ceiling (prefer lower risk tools)
        allowed_tools.sort(key=lambda t: t.risk_ceiling)
        
        self.logger.info(
            f"Filtered {len(allowed_tools)} tools for intent "
            f"(action={intent.highest_risk_action.value}, risk={intent.risk_level})",
            extra={"module_tag": "AGENTGUARD-ToolRegistry"}
        )
        
        for tool in allowed_tools:
            self.logger.info(
                f"Allowed tool for intent: TOOL_NAME: '{tool.name}' TOOL_CATEGORY: '{tool.category.value}' TOOL_RISK_CEILING: {tool.risk_ceiling} TOOL_DOMAINS: {[d.value for d in tool.domains]}'",
                extra={"module_tag": "AGENTGUARD-ToolRegistry"}
            )

        return allowed_tools
    
    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._tools)
    
    def __contains__(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._tools
    
    def __repr__(self) -> str:
        return f"ToolRegistry(tools={len(self._tools)})"




# EXCEPTIONS

class ToolRegistryError(Exception):
    """Base exception for tool registry errors."""
    pass


class ToolNotFoundError(ToolRegistryError):
    """Raised when a requested tool is not found."""
    pass


class DuplicateToolError(ToolRegistryError):
    """Raised when attempting to register a duplicate tool."""
    pass


class NoToolsAllowedError(ToolRegistryError):
    """Raised when no tools are allowed for a given intent."""
    pass