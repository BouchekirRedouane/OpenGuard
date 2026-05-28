from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple

from ..policy.policy_mgr import PolicyManager
from ..policy.data_policy_mgr import PolicyDataManager
from ..tool_mgr.tool_spec import ToolSpec

class PolicyGenerationPipelineBase(ABC):

    @abstractmethod
    def run_policy_generation_pipeline(
        self,
        user_request_raw: str,
        intent_scoped_tools: List[ToolSpec],
        system_inst: str,
        template_dir: str,
        max_repair_iter: int = 3,
    ) -> Tuple[PolicyManager, PolicyDataManager, str]:
        """Full pipeline orchestration method."""
        pass
