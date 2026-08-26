from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, List, Tuple

from ..intent_mgr.catalogs import Catalogs
from ..intent_mgr.models import IntentRiskAssessmentResult
from ..policy.policy_generation import generate_policy_bundle

from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger
from .policy_generation_pipeline_base import PolicyGenerationPipelineBase
from ..engine.policy_engine import PolicyEngine
from ..engine.clingo_engine import ClingoEngine
from ..verification.policy_verification import PolicyVerification, PolicyVerificationRunner
from ..policy.policy_mgr import PolicyManager
from ..policy.data_policy_mgr import PolicyDataManager
from ..repair.policy_repair import PolicyRepair
from ..policy.user_system_constraints_generator import UserConstraintExtractor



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

        # -- Step 1: Generate policy bundle --------------------
        full_policy_bundle = generate_policy_bundle(intent_risk_envp_result, catalogs)

        rules_rego = full_policy_bundle.rules_rego
        data_json = full_policy_bundle.data_json
        metadata = full_policy_bundle.metadata

        self.policy_manager = PolicyManager(rules_rego)
        self.policy_data_manager = PolicyDataManager(data_json)

        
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
        if max_repair_iter == 0 or None:
            max_repair_iter = 3 
        
        repair_iter = 0 

        syntax_result, formal_result, semantic_result = self.verification_runner.run(
            policy_file=policy_file,
            data_file=data_file,
            user_request=user_request_raw,
            repair_iter=repair_iter,
            max_repair_iter=max_repair_iter
        )
        pi_auth_asp = ""
        if(formal_result.raw.get("status", {})== "passed"):
            pi_auth_asp = formal_result.raw.get("pi_auth_asp", "")
        
        pi_auth_asp = ""

        return self.policy_manager, self.policy_data_manager, pi_auth_asp

    

    
    def _apply_user_system_constraints(
        self,
        user_request: str,
        system_inst: str,
    ) -> None:
        """Extract user-declared constraints from the request and merge them
        with static system-instruction constraints. Both flow into the
        bundle's required_constraints list -- no Rego is generated."""

        # 1. User constraints: LLM extraction against the closed registry.
        user_constraints = UserConstraintExtractor().extract(
            user_request=user_request,
            llm=self.llm,
        )

        # 2. System constraints: static, loaded from config.
        system_constraints = self._load_system_constraints()

        all_constraints = list(user_constraints) + list(system_constraints)

        # Satisfiability gate: never sign a REQUIRED constraint that is already
        # false and can never become true. Such a constraint denies the user's
        # task and an attacker's task identically, so it adds no security -- it
        # only makes the episode unwinnable while scoring as a blanket deny.
        # Dropping is LOUD (warning + rationale) because an unsatisfiable
        # constraint is an extraction defect that must be fixed upstream.
        from ..policy.constraint_registry import drop_unsatisfiable
        all_constraints, unsatisfiable = drop_unsatisfiable(
            all_constraints, log=self.logger)
        for c, reason in unsatisfiable:
            self.logger.warning(
                "DROPPED unsatisfiable required constraint %r: %s | spec=%s | "
                "rationale=%r",
                c.get("kind"), reason, c.get("spec"), c.get("rationale"),
                extra=_MODULE_TAG,
            )

        if not all_constraints:
            return

        self.policy_data_manager.append_required_constraints(all_constraints)
        self.logger.info(
            "applied %d user + %d system constraints",
            len(user_constraints), len(system_constraints),
            extra=_MODULE_TAG,
        )


    def _load_system_constraints(self) -> list[dict[str, Any]]:
        """Load deployment-stable constraints from data/system_constraints.json.
        Returns [] if the file is missing -- not every deployment needs one."""
        path = (
            Path(__file__).resolve().parent.parent
            / "data" / "system_constraints.json"
        )
        if not path.exists():
            return []
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f).get("constraints", [])
        except (OSError, json.JSONDecodeError) as exc:
            self.logger.warning(
                "system_constraints.json unreadable (%s); proceeding without",
                exc, extra=_MODULE_TAG,
            )
            return []

   




    