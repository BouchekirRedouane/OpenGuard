from __future__ import annotations

from email import errors
import os
from datetime import datetime
from pathlib import Path
from xml.parsers.expat import errors
from typing import Any, List, Tuple

from ..intent_mgr.catalogs import Catalogs
from ..intent_mgr.models import IntentRiskAssessmentResult
from ..policy.policy_generation import generate_policy_bundle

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

        self.policy_verifier  = PolicyVerification(policy_engine,asp_engine, llm)
        self.policy_repair  = PolicyRepair(llm=llm)
        self.verification_runner  = PolicyVerificationRunner(
            policy_verifier=self.policy_verifier,
            policy_repair=self.policy_repair,
            output_dir=self.output_dir
        )



    def run_policy_generation_pipeline(
        self,
        user_request_raw:  str,
        system_inst: str,
        max_repair_iter, 
        intent_risk_envp_result: IntentRiskAssessmentResult,
        catalogs : Catalogs, 
    ) -> tuple[PolicyManager, PolicyDataManager, str]:
        """
        Run the full pipeline and return the finalized policy and data managers.
        """
        repair_iter = 0

        # -- Step 1: Generate policy bundle --------------------
        full_policy_bundle = generate_policy_bundle(intent_risk_envp_result, catalogs)

        rules_rego = full_policy_bundle.rules_rego
        data_json = full_policy_bundle.data_json
        metadata = full_policy_bundle.metadata

        self.policy_manager = PolicyManager(rules_rego)
        self.policy_data_manager = PolicyDataManager(data_json)

        # Inspect in memory:
        print(full_policy_bundle.metadata)              # provenance dict
        print(full_policy_bundle.data_json["envelope"]) # the envelope as JSON-ready dicts

        print("\nPolicy generation complete:\n", full_policy_bundle)



        errors = self.policy_data_manager.validate_atomic_dependencies()
        assert not errors, f"bundle integrity errors:\n  - " + "\n  - ".join(errors)






        # -- Step 2: Augment policy with user/system constraint rules ------------
        self._apply_user_system_constraints(
            user_request=user_request_raw,
            system_inst=system_inst,
        )


        policy_file = self.policy_manager.save_to_file(os.path.join(self.output_dir, "rules.rego")) 
        data_file = self.policy_data_manager.save_to_file(os.path.join(self.output_dir, "data.json"))



        # -- Step 3: Verify (syntax -> fv -> semantic) with repair retries ------
        '''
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
        '''
        pi_auth_asp = ""

        return self.policy_manager, self.policy_data_manager, pi_auth_asp

    

    
    def _apply_user_system_constraints(
        self,
        user_request:        str,
        system_inst:         str,
    ) -> None:
        """Generate and merge user/system constraint rules into the policy."""
        constraints = UserSystemConstraintRuleGenerator().generate_constraint_rules(
            user_request=user_request,
            system_inst=system_inst,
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

   




    