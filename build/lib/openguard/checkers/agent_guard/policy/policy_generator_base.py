from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple

from .rego.generator.policy_manager_rego import PolicyRegoManager
from .rego.generator.data_policy_manager_rego import RegoDataManager
from ..intent_mgr.intent import Intent
from ..tool_mgr.tool_spec import ToolSpec

class PolicyGeneratorBase(ABC):

    @abstractmethod
    def generate_policy(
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
