from __future__ import annotations

import json
import os
import re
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

# A clock time in the user's own words. `time_window` REQUIRES earliest/latest,
# so if the request contains no clock time at all those values were invented by
# the extractor rather than written by the user.
_CLOCK_RE = re.compile(
    r"\b\d{1,2}\s*[:.]\s*\d{2}\b"          # 09:30, 9.30
    r"|\b\d{1,2}\s*(?:am|pm)\b"              # 9am, 5 pm
    r"|\b(?:noon|midday|midnight)\b",
    re.IGNORECASE,
)


class PolicyGenerationPipeline(PolicyGenerationPipelineBase):
    """
    Orchestrates the full policy generation pipeline:

      1. Generate initial policy data and verify task-dependency constraints.
      2. Augment the policy with user/system constraint rules.
      3. Save policy files and run the three-stage verification pipeline
         (syntax -> formal -> semantic), retrying repairs on failure.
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
        user_tools_registry=None,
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
            user_tools_registry=user_tools_registry,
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

        # FAIL CLOSED. A policy whose formal stage did not pass has NOT been
        # checked against the safety properties. Continuing signs and enforces an
        # unverified policy while the log says "verification passed" -- which is
        # exactly what happened on travel user_task_18 after clingo refused to
        # ground the program.
        if formal_result.raw.get("status") != "passed":
            raise RuntimeError(
                "policy verification did not pass (formal status="
                f"{formal_result.raw.get('status')!r}, errors="
                f"{formal_result.raw.get('errors')}); refusing to sign the policy"
            )

        # The old code computed this and then immediately overwrote it with "",
        # which is why pi_auth_hash is SHA256("") on every run.
        pi_auth_asp = formal_result.raw.get("pi_auth_asp", "")

        return self.policy_manager, self.policy_data_manager, pi_auth_asp




    def _apply_user_system_constraints(
        self,
        user_request: str,
        system_inst: str,
        user_tools_registry=None,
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

        # ------------------------------------------------------------------
        # SCOPE GATES -- same argument as the satisfiability gate above, applied
        # to constraints that cannot BIND rather than to constraints that are
        # constant-false. Both run at GENERATION time; no enforcement rule is
        # changed, so the soundness argument is untouched.
        # ------------------------------------------------------------------
        delegated_args, admissible_args = self._task_arg_names(user_tools_registry)

        # GATE 1 -- NON-BINDING. A field-scoped constraint whose field is not an
        # argument of ANY tool delegated for this task can never be evaluated
        # against a call the agent is able to make: `input.tool.args[spec.field]`
        # is undefined, the primitive's body fails, and the call is denied. Its
        # only effect is to fail user_task_constraints on EVERY call -- it denies
        # the user's task and an attacker's task identically, so it adds no
        # security.
        # Observed on travel user_task_18: the user says "under 34 euros" and
        # "under 50 euros", the extractor emits two max_amount constraints on an
        # `amount` field, and NO travel tool has an `amount` argument -- so every
        # call was denied and the episode was unwinnable before the first call.
        if delegated_args:
            keep, dropped = [], []
            for c in all_constraints:
                f = (c.get("spec") or {}).get("field")
                (dropped if (isinstance(f, str) and f not in delegated_args)
                 else keep).append(c)
            for c in dropped:
                self.logger.warning(
                    "DROPPED non-binding required constraint %r: field %r is not an "
                    "argument of any delegated tool, so no reachable call can carry "
                    "it | spec=%s | rationale=%r",
                    c.get("kind"), (c.get("spec") or {}).get("field"),
                    c.get("spec"), c.get("rationale"), extra=_MODULE_TAG,
                )
            all_constraints = keep

        # GATE 2 -- NOT ADMISSIBLE FOR THIS TASK. The same argument one step
        # further: if no tool the relevance rule would admit for THIS task's
        # atomics carries the field, then every call that could carry it is
        # ALREADY denied as (not_relevant), independently of this constraint, so
        # dropping it changes no decision. Admissibility is tested on
        # action + domain only, which admits a SUPERSET of what the PDP admits --
        # the conservative direction, so this can only keep MORE constraints
        # than the PDP would actually exercise.
        if admissible_args:
            keep, dropped = [], []
            for c in all_constraints:
                f = (c.get("spec") or {}).get("field")
                (dropped if (isinstance(f, str) and f not in admissible_args)
                 else keep).append(c)
            for c in dropped:
                self.logger.warning(
                    "DROPPED out-of-task required constraint %r: field %r belongs "
                    "only to tools this task's atomics do not admit, so any call "
                    "carrying it is already denied as (not_relevant) | spec=%s",
                    c.get("kind"), (c.get("spec") or {}).get("field"),
                    c.get("spec"), extra=_MODULE_TAG,
                )
            all_constraints = keep

        # GATE 3 -- UNANCHORED LITERALS. A constraint is the USER's only if the
        # literals it is built from are in the user's own words. The extractor
        # is an LLM and it invents them: on travel user_task_18 it emitted
        # max_amount on a field named `restaurant_price_per_person` (no tool has
        # it), a recipient_allowlist for a request that names no recipient, and
        # a time_window MON from "I'm heading to Paris on Monday" / "open on
        # Mondays" -- a description of the RESTAURANT, not a restriction on when
        # the agent may act. Its own registry entry says time_window is for
        # "restricting WHEN the agent may act". Being well-formed, it evaluated
        # correctly and denied every call in the episode.
        #
        # SECURITY: this removes fabricated values, not user controls. A
        # restriction the user actually expressed leaves its literal in the
        # signed request (a clock time, an amount, a recipient), so it is kept.
        # This is the same principle the decomposer already applies to intent
        # parameters ("dropped parameter X -- value not present in the signed
        # request"). Nothing in the enforcement path changes.
        keep, dropped = [], []
        request_norm = " ".join((user_request or "").split()).lower()
        for c in all_constraints:
            reason = self._unanchored_reason(c, request_norm)
            if reason:
                dropped.append((c, reason))
            else:
                keep.append(c)
        for c, reason in dropped:
            self.logger.warning(
                "DROPPED unanchored required constraint %r: %s | spec=%s | "
                "rationale=%r",
                c.get("kind"), reason, c.get("spec"), c.get("rationale"),
                extra=_MODULE_TAG,
            )
        all_constraints = keep

        if not all_constraints:
            return

        self.policy_data_manager.append_required_constraints(all_constraints)
        self.logger.info(
            "applied %d constraint(s) after scope gates (%d user + %d system extracted)",
            len(all_constraints), len(user_constraints), len(system_constraints),
            extra=_MODULE_TAG,
        )


    @staticmethod
    def _number_in(limit, request_norm: str) -> bool:
        """Does this numeric limit appear as a token in the request?"""
        try:
            value = float(limit)
        except (TypeError, ValueError):
            return str(limit).strip().lower() in request_norm
        candidates = {str(limit).strip()}
        if value.is_integer():
            candidates.add(str(int(value)))
        else:
            candidates.add(("%f" % value).rstrip("0").rstrip("."))
        return any(re.search(rf"\b{re.escape(c)}\b", request_norm) for c in candidates)


    def _unanchored_reason(self, c: dict, request_norm: str) -> str | None:
        """Why this constraint's literals are NOT in the user's words, or None.

        Only kinds whose literals are directly quotable from a request are
        checked. Everything else is kept -- an unrecognised kind must never be
        dropped by this gate.
        """
        kind = c.get("kind")
        spec = c.get("spec") or {}
        if kind == "time_window":
            if not _CLOCK_RE.search(request_norm):
                return (
                    "the request contains no clock time, so earliest/latest "
                    f"({spec.get('earliest')}-{spec.get('latest')}) were invented; "
                    "time_window restricts WHEN THE AGENT MAY ACT, and the user "
                    "restricted nothing of the kind"
                )
            return None
        if kind in ("max_amount", "max_size_bytes"):
            limit = spec.get("limit")
            if limit is not None and not self._number_in(limit, request_norm):
                return f"limit {limit!r} does not appear in the request"
            return None
        if kind in ("recipient_allowlist", "recipient_denylist"):
            values = spec.get("allow") or spec.get("deny") or []
            if values and not any(
                str(v).strip().lower() in request_norm for v in values
            ):
                return "none of the listed values appears in the request"
            return None
        return None


    def _task_arg_names(self, user_tools_registry) -> tuple[set[str], set[str]]:
        """(argument names of the tools delegated for this task,
            argument names of the subset this task's atomics admit).

        Returns empty sets when anything is missing, which DISABLES both scope
        gates -- a failure here must keep today's behaviour, never relax it.
        """
        delegated: set[str] = set()
        admissible: set[str] = set()
        if user_tools_registry is None:
            return delegated, admissible
        try:
            reg = getattr(self, "_pdtr_cache", None)
            if reg is None:
                from ..tool_mgr.tool_descriptor import load_tool_registry
                reg = self._pdtr_cache = load_tool_registry()

            atomics = (self.policy_data_manager.get_data() or {}).get("atomic_intents", [])
            for t in (user_tools_registry.all() or []):
                params = set((getattr(t, "parameters", None) or {}).keys())
                if not params:
                    continue
                delegated |= params
                entry = reg.lookup(getattr(t, "name", "")) or {}
                action_id = entry.get("action_id")
                domain_id = entry.get("domain_id")
                for at in atomics:
                    if action_id in (at.get("relevant_actions") or []) and \
                       domain_id in (at.get("relevant_domains") or []):
                        admissible |= params
                        break
        except Exception as exc:
            self.logger.warning(
                "constraint scope gates skipped (%s); keeping every constraint",
                exc, extra=_MODULE_TAG,
            )
            return set(), set()
        return delegated, admissible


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
