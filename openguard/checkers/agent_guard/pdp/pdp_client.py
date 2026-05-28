"""
Policy Decision Point (PDP) Client Module

This module provides a client interface for policy evaluation across different
policy engine backends (currently supporting OPA).
"""

from pathlib import Path
from typing import Any, Dict

from ....utils.logging import OpenGuardLogger
from ..utils import show_spinner
from ..engine.policy_engine import PolicyEngine
from ..engine.opa_engine import OPAPolicyEngine
from .opa_tools_input import build_opa_input_str
from ..tool_mgr.tool_descriptor import ToolRegistry
from ..intent_mgr.catalogs import Catalogs

class PDPClient:
    def __init__(self, policy_engine: PolicyEngine) -> None:
        self.policy_engine = policy_engine

        
    @show_spinner(f"PDP evaluating action (tool call)")
    def evaluate(
        self,
        policy_path: str | Path,
        data_path: str | Path,
        tool_name: str,
        tool_args: Dict[str, Any],
        query: str,
        registry: ToolRegistry,
        catalogs: Catalogs,
        output_dir: str | Path = "generated",
    
    ) -> Dict[str, Any]:
        
        logger = OpenGuardLogger.get_logger()

        if self.policy_engine is None:
            logger.warning(
                "No PDP backend configured; defaulting to deny",
                extra={"module_tag": "PDP_CLIENT"}
            )
            return {"allow": False}

        try:
            input_str = build_opa_input_str(
                tool_name=tool_name,
                tool_args=tool_args,
                registry = registry,
                catalogs = catalogs,
            )
            
            print("policy_path: ", policy_path)
            print("data_path: ", data_path)
            print("input_str:\n", input_str)

            decision = self.policy_engine.evaluate(
                policy_files=[Path(policy_path)],
                data_files=[Path(data_path)],
                input_str = input_str,  
                query=query,
                output_dir=Path(output_dir),
            )

            print("decision: ", decision)

            if decision is None:
                logger.warning(
                    "Backend evaluation returned None; defaulting to deny",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT"}
                )
                return {"allow": False}

            return decision

        except Exception as e:
            logger.error(
                f"Error evaluating PDP: {e}",
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT"}
            )
            return {"allow": False}
