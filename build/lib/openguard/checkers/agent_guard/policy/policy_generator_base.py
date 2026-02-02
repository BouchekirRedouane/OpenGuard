from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple
from ....llm.llm_base import BaseLLM
from .rego.generator.policy_manager_rego import PolicyRegoManager
from .rego.generator.data_policy_manager_rego import RegoDataManager


class PolicyGeneratorBase(ABC):

    @abstractmethod
    def generate_policy(
        self,
        user_request: str,
        available_tools: List[Dict[str, Any]],
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ) -> Tuple[PolicyRegoManager, RegoDataManager]:
        """Full pipeline orchestration method."""
        pass
