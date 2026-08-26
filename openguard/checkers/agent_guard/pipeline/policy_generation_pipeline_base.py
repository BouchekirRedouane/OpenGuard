from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Tuple

from ..intent_mgr.models import IntentRiskAssessmentResult

from ..intent_mgr.catalogs import Catalogs
from ..policy.policy_mgr import PolicyManager
from ..policy.data_policy_mgr import PolicyDataManager
from ..tool_mgr.tool_spec import ToolSpec

class PolicyGenerationPipelineBase(ABC):

    @abstractmethod
    def run_policy_generation_pipeline(
        self,
        user_request_raw: str,
        system_inst: str,
        max_repair_iter: int,
        intent_risk_envp_result : IntentRiskAssessmentResult,   
        catalogs : Catalogs, 
        user_tools_registry=None,
    ) -> Tuple[PolicyManager, PolicyDataManager, str]:
        """Full pipeline orchestration method.

        `user_tools_registry` carries the tools delegated for THIS task. It is
        optional: when it is None the constraint scope gates are disabled and
        the pipeline behaves exactly as before.
        """
        pass

