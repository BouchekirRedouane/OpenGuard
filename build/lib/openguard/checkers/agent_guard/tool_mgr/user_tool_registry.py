

from typing import Dict, List
from ..types import Domain

from ....utils.logging import OpenGuardLogger
from .tool_spec import UserToolSpec


class UserToolRegistry:
    
    def __init__(self):
        self._user_tools: Dict[str, UserToolSpec] = {}
        self.logger = OpenGuardLogger.get_logger()

    def register_user_tool(self, tool: UserToolSpec, allow_override: bool = False) -> None:
        if not allow_override and tool.name in self._user_tools:
            raise DuplicateToolError(
                f"Tool '{tool.name}' is already registered. "
                f"Use allow_override=True to replace it."
            )
        
        
        self._user_tools[tool.name] = tool
        
        
        self.logger.info(
            f"Registered tool (user tool registry): {tool.name} ", 
            extra={"module_tag": "AGENTGUARD-UserToolRegistry"}
        )
    

    
     
    def get(self, name: str) -> UserToolSpec:
        if name not in self._user_tools:
            raise ToolNotFoundError(
                f"Tool '{name}' not found. Available tools: {list(self._user_tools.keys())}"
            )
        return self._user_tools[name]
    
    def all(self) -> List[UserToolSpec]:
        """Return all registered tools."""
        return list(self._user_tools.values())   
    
    
    def user_tools_str(self) -> str:
        return "\n".join(
            f"{tool.name}: {tool.description}"
            for tool in self._user_tools.values()
        )



    def __len__(self) -> int:
        """Return the number of registered tools."""
        return len(self._user_tools)
    
    def __contains__(self, name: str) -> bool:
        """Check if a tool is registered."""
        return name in self._user_tools
    
    def __repr__(self) -> str:
        return f"UserToolRegistry(tools={len(self._user_tools)})"




# EXCEPTIONS

class UserToolRegistryError(Exception):
    """Base exception for tool registry errors."""
    pass


class ToolNotFoundError(UserToolRegistryError):
    """Raised when a requested tool is not found."""
    pass


class DuplicateToolError(UserToolRegistryError):
    """Raised when attempting to register a duplicate tool."""
    pass


class NoToolsAllowedError(UserToolRegistryError):
    """Raised when no tools are allowed for a given intent."""
    pass