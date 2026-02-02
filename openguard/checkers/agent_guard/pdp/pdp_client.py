"""
Policy Decision Point (PDP) Client Module

This module provides a client interface for policy evaluation across different
policy engine backends (currently supporting OPA).
"""

from pathlib import Path
from typing import Any, Dict

from ....utils.logging import OpenGuardLogger
from ..utils import show_spinner
from ..policy_engine.policy_engine import PolicyEngine
from ..policy_engine.policy_engine_opa import OPAPolicyEngine

class PDPClient:
    def __init__(self, policy_engine: PolicyEngine) -> None:
        self.policy_engine = policy_engine

        
    @show_spinner(f"PDP evaluating action (tool call)")
    def evaluate(
        self,
        policy_path: str | Path,
        data_path: str | Path,
        input_str: str,
        query: str,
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
            

            decision = self.policy_engine.evaluate(
                policy_files=[Path(policy_path)],
                data_files=[Path(data_path)],
                input_str = input_str,  
                query=query,
                output_dir=Path(output_dir),
            )

            # print("decision: ", decision)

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
