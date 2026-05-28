from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple

from .policy.policy_mgr import PolicyRegoManager
from .policy.data_policy_mgr import RegoDataManager
from .intent_mgr.intent import Intent
from .tool_mgr.tool_spec import ToolSpec

class PolicyGeneratationPiplineBase(ABC):

    @abstractmethod
    def policy_generation_pipline(
        self,
        user_request: str,
        generated_intent: Intent, 
        intent_scoped_tools: List[ToolSpec],
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ) -> Tuple[PolicyRegoManager, RegoDataManager]:
        """Full pipeline orchestration method."""
        pass
