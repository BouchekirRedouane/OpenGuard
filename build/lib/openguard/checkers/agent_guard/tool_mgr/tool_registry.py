
from typing import Dict, List

from ..types import Domain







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