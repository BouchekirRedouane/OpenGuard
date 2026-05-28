from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, List, Tuple

from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger
from .policy_generatation_pipline_base import PolicyGenerationPipelineBase
from ..engine.policy_engine import PolicyEngine
from ..engine.asp_engine import ClingoEngine
from ..verification.policy_verification import PolicyVerification, PolicyVerificationRunner
from ..policy.policy_mgr import PolicyManager
from ..policy.data_policy_mgr import PolicyDataManager
from ..repair.policy_repair import PolicyRepair
from ..policy.user_system_constraints_generator import UserSystemConstraintRuleGenerator
from ..tool_mgr.tool_spec import ToolSpec
from ..policy.policy_data_generator import PolicyDataGenerator

_MODULE_TAG = {"module_tag": "AGENTGUARD-PolicyGenerationPipeline"}


class PolicyGenerationPipeline(PolicyGenerationPipelineBase):
    """
    Orchestrates the full policy generation pipeline:

      1. Generate initial policy data and verify task-dependency constraints.
      2. Augment the policy with user/system constraint rules.
      3. Save policy files and run the three-stage verification pipeline
         (syntax → formal → semantic), retrying repairs on failure.
    """

    def __init__(self, policy_engine: PolicyEngine, asp_engine: ClingoEngine, output_dir: str, llm: BaseLLM) -> None:
        self.output_dir = output_dir
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.policy_engine = policy_engine
        self.logger = OpenGuardLogger.get_logger()

        self.policy_manager = PolicyManager()
        self.policy_data_manager: PolicyDataManager 

        self.policy_data_generator = PolicyDataGenerator()
        self.policy_verifier  = PolicyVerification(policy_engine,asp_engine, llm)
        self.policy_repair  = PolicyRepair(llm=llm)
        self.verification_runner  = PolicyVerificationRunner(
            policy_verifier=self.policy_verifier,
            policy_repair=self.policy_repair,
            output_dir=self.output_dir
        )



    def run_policy_generation_pipeline(
        self,
        user_request_raw: str,
        intent_scoped_tools: List[ToolSpec],
        system_inst: str,
        template_dir: str,
        max_repair_iter: int = 3,
    ) -> Tuple[PolicyManager, PolicyDataManager, str]:
        """Full pipeline orchestration method."""
        return [None, None, ""] # type: ignore


    
'''
    def run_policy_generation_pipeline(
        self,
        user_request:  str,
        generated_intent:  Intent,
        intent_scoped_tools: list[ToolSpec],
        system_inst: str,
        template_dir: str,
        max_repair_iter: int = 3,
    ) -> tuple[PolicyManager, PolicyDataManager, str]:
        """
        Run the full pipeline and return the finalized policy and data managers.
        """
        repair_iter = 0

        # -- Step 1: Generate & validate initial policy data --------------------
        repair_iter = self._generate_and_validate_policy_data(
            user_request=user_request,
            generated_intent=generated_intent,
            intent_scoped_tools=intent_scoped_tools,
            system_inst=system_inst,
            template_dir=template_dir,
            repair_iter=repair_iter,
            max_repair_iter=max_repair_iter,
        )

        # -- Step 2: Augment policy with user/system constraint rules ------------
        self._apply_user_system_constraints(
            user_request=user_request,
            system_inst=system_inst,
            intent_scoped_tools=intent_scoped_tools,
        )
        policy_file, data_file = self._save_policy_files()

        # -- Step 3: Verify (syntax -> fv -> semantic) with repair retries ------
        syntax_result, formal_result, semantic_result = self.verification_runner.run(
            policy_file=policy_file,
            
            data_file=data_file,
            user_request=user_request,
            intent_scoped_tools=intent_scoped_tools,
            repair_iter=repair_iter,
            max_repair_iter=max_repair_iter,
        )
        pi_auth_asp = ""
        if(formal_result.raw.get("status", {})== "passed"):
            pi_auth_asp = formal_result.raw.get("pi_auth_asp", "")
    
        return self.policy_manager, self.policy_data_manager, pi_auth_asp

    



    def _generate_and_validate_policy_data(
        self,
        user_request:        str,
        generated_intent:    Intent,
        intent_scoped_tools: list[ToolSpec],
        system_inst:         str,
        template_dir:        str,
        repair_iter:         int,
        max_repair_iter:     int,
    ) -> int:
        """
        Generate initial policy data and iteratively repair task-dependency
        violations until they pass or *max_repair_iter* is exhausted.

        Returns the updated *repair_iter* counter.
        """
        initial_policy_content = self.policy_manager.get_content()

        while repair_iter < max_repair_iter:
            initial_data = self.policy_data_generator.generate_initial_policy_data(
                intent=generated_intent,
                system_inst=system_inst,
                allowed_tools_from_intent=intent_scoped_tools,
                initial_policy_content=initial_policy_content,
                llm=self.llm,
                template_dir=template_dir,
            )
            self.policy_data_manager = PolicyDataManager(initial_data)

            check_result = self.policy_verifier.check_data_task_dependencies(
                policy_data_manager=self.policy_data_manager
            )

            if check_result["status"] != "failed":
                break

            self.logger.warning(
                "Policy verification failed [check_data_task_dependencies] "
                "(attempt %d/%d):\n%s",
                repair_iter + 1, max_repair_iter, check_result,
                extra=_MODULE_TAG,
            )

            repaired_data = self.policy_repair.repair_data_task_dependencies(
                user_request=user_request,
                system_inst=system_inst,
                intent_scoped_tools=intent_scoped_tools,
                policy_manager=self.policy_manager,
                policy_data_manager=self.policy_data_manager,
                check_result=check_result,
            )
            self.policy_data_manager.set_data(repaired_data)
            repair_iter += 1

        return repair_iter

    
    def _apply_user_system_constraints(
        self,
        user_request:        str,
        system_inst:         str,
        intent_scoped_tools: list[ToolSpec],
    ) -> None:
        """Generate and merge user/system constraint rules into the policy."""
        constraints = UserSystemConstraintRuleGenerator().generate_constraint_rules(
            user_request=user_request,
            system_inst=system_inst,
            intent_scoped_tools=intent_scoped_tools,
            current_data_json=self.policy_data_manager.get_data(),
            initial_policy_content=self.policy_manager.get_content(),
            llm=self.llm,
            template_dir="",
        )

        if not constraints:
            return

        for rule_name in ("user_task_constraints", "system_instruction_constraints"):
            rule_content = constraints.get(rule_name)
            if rule_content:
                self.policy_manager.set_rule_by_name(
                    rule_name=rule_name,
                    rule_content=rule_content,
                )

   
    def _save_policy_files(self) -> tuple[str, str]:
        """Persist policy and data files with a shared timestamp. Returns their paths."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        data_file = os.path.join(self.output_dir, f"data_{timestamp}.json")
        self.policy_data_manager.save_to_file(data_file)

        policy_file = os.path.join(self.output_dir, f"policy_{timestamp}.rego")
        self.policy_manager.save_to_file(policy_file)

        return policy_file, data_file

'''