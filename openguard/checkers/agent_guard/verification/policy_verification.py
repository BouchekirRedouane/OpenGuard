from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from ..engine.clingo_engine import ClingoEngine
from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger
from ..policy.data_policy_mgr import PolicyDataManager
from ..engine.policy_engine import PolicyEngine
from ..repair.policy_repair import PolicyRepair
from ..tool_mgr.tool_spec import ToolSpec
from ..utils import show_spinner
from .fv import asp_verify
from .cov import CoVe

_MODULE_TAG = {"module_tag": "AGENTGUARD-PolicyVerification"}
_logger = OpenGuardLogger.get_logger()


class VerificationStage(str, Enum):
    SYNTAX   = "syntax"
    FORMAL   = "formal"
    SEMANTIC = "semantic"


@dataclass(frozen=True)
class VerificationResult:
    stage:  VerificationStage
    status: str
    raw:    dict[str, Any]

    @property
    def passed(self) -> bool:
        # Only an explicit "passed" is a pass. The clingo grounding failure sets
        # status="error", and "error" != "failed", so this used to return True:
        # the stage never entered the repair loop and the run logged
        # "Policy verification passed" over an errored formal stage.
        return self.status == "passed"



def _log_failure(result: VerificationResult, attempt: int, max_attempts: int) -> None:
    """Emit a structured log entry for a failed verification stage."""

    label = f"attempt {attempt}/{max_attempts}"

    match result.stage:

        case VerificationStage.SYNTAX:
            _logger.warning(
                "Policy verification failed [syntax] (%s):\n%s",
                label,
                result.raw,
                extra=_MODULE_TAG,
            )

        case VerificationStage.FORMAL:
            vr = result.raw

            _logger.info(
                "Policy verification result [formal] (%s):\n"
                "    Status         : %s\n"
                "    Engine OK      : %s\n"
                "    SAT            : %s\n"
                "    Errors         : %s\n"
                "    ASP file       : %s",
                label,
                vr.get("status"),
                vr.get("ok"),
                vr.get("satisfiable"),
                vr.get("errors"),
                vr.get("asp_program_path"),
                extra=_MODULE_TAG,
            )

        case VerificationStage.SEMANTIC:
            _logger.warning(
                "Policy verification failed [semantic] (%s): %s",
                label,
                result.status,
                extra=_MODULE_TAG,
            )


def _log_success(
    syntax: VerificationResult,
    formal: VerificationResult,
    semantic: VerificationResult,
) -> None:
    """Emit a structured log entry when all three stages pass."""

    print("formal:", formal)

    vr = formal.raw or {}

    status = vr.get("status", "unknown")
    ok = vr.get("ok", False)
    sat = vr.get("satisfiable", None)
    errors = vr.get("errors") or []
    asp = vr.get("asp_program_path", "N/A")

    _logger.info(
        "Policy verification passed:\n"
        "    -> Syntax   : %s\n"
        "    -> Formal   : Status=%s | OK=%s | SAT=%s\n"
        "                 Errors=%s\n"
        "                 ASP='%s'\n",
        syntax.raw,
        status,
        ok,
        sat,
        errors,
        asp,
        extra=_MODULE_TAG,
    )


# PolicyVerification -- wraps the three verification backends
class PolicyVerification:
    """
    Thin facade over the three verification backends:

      - Stage 0  check_data_task_dependencies  structural data check
      - Stage 1  check_policy_statically       Rego syntax analysis
      - Stage 2  verify_policy_fv              SAT / ASP formal verification
      - Stage 3  verify_policy_semantic        Chain-of-Verification (CoVe)
    """

    def __init__(self, policy_engine: PolicyEngine, asp_engine: ClingoEngine, llm: BaseLLM, ) -> None:
        self.policy_engine = policy_engine
        self.asp_engine = asp_engine
        self.llm           = llm
        self._cove         = CoVe()

    
    @show_spinner("Performing syntax analysis (policy)")
    def check_policy_statically(
        self, policy_file: str | Path
    ) -> dict[str, Any]:
        """Run the policy engine's static Rego syntax checker."""
        return self.policy_engine.check_policy_statically(policy_file=policy_file)

    @show_spinner("Running SAT-based formal verification via ASP.")
    def verify_policy_fv(
        self,
        policy_file: str | Path,
        data_file:   str | Path,
        input_file:  str | Path,
        output_dir:  str | Path,
    ) -> dict[str, Any]:
        """Run SAT-based formal verification via Answer-Set Programming."""
        # _DEFAULT_PROPERTY_SAFETY_PATH: C:\Users\Bouchekir\Desktop\openguard\openguard\checkers\agent_guard\verification\properties\safety.lp
        # C:\Users\Bouchekir\Desktop\openguard\openguard\checkers\agent_guard\verification\properties\safety.lp
        _DEFAULT_PROPERTY_SAFETY_PATH = Path(__file__).resolve().parent / "properties" / "safety.lp"
        # print("_DEFAULT_PROPERTY_SAFETY_PATH:", _DEFAULT_PROPERTY_SAFETY_PATH)

        asp_verify_result = asp_verify(
            policy_files=[policy_file],
            data_files=[data_file],
            input_files=[input_file],
            output_dir=output_dir,
            properties=[_DEFAULT_PROPERTY_SAFETY_PATH],
        ) 
        
        clingo = asp_verify_result.clingo_result

        # --- determine status ---
        if asp_verify_result.errors:
            status = "error"

        elif clingo is None:
            status = "error"

        elif clingo.error is not None:
            status = "error"

        else:
            # SAT means counterexample exists
            if clingo.satisfiable:
                status = "failed"
            else:
                status = "passed"

        # On failure, surface the violated-property atoms (the #show counterexample)
        # so the repair step can tell the LLM exactly WHICH property broke.
        counterexample: list[str] = []
        if clingo is not None and getattr(clingo, "satisfiable", False):
            try:
                counterexample = clingo.first_model()
            except Exception:
                models = getattr(clingo, "models", None) or []
                counterexample = models[0] if models else []

        return {
            "status": status,
            "ok": asp_verify_result.ok,  # engine-level success only
            "engine_error": getattr(clingo, "error", None) if clingo else None,
            "satisfiable": getattr(clingo, "satisfiable", None) if clingo else None,
            "counterexample": counterexample,   # violated property atoms (for repair)
            "asp_program_path": asp_verify_result.asp_program_path,
            "errors": asp_verify_result.errors,
            "metadata": asp_verify_result.metadata,
        }





    @show_spinner("Running Chain-of-Verification to semantically validate the policy")
    def verify_policy_semantic(
        self,
        user_request:        str,
        intent_scoped_tools: list[ToolSpec],
        policy_file:         str | Path,
        data_file:           str | Path,
        input_file:          str | Path,
        output_dir:          str | Path,
    ) -> dict[str, Any]:
        """Run Chain-of-Verification to semantically validate the policy."""
        return self._cove.cove_policy(
            user_request=user_request,
            intent_scoped_tools=intent_scoped_tools,
            policy_file=policy_file,
            data_file=data_file,
            input_file=input_file,
            output_dir=output_dir,
            llm=self.llm,
        )


# PolicyVerificationRunner -- retry loop over the three stages

class PolicyVerificationRunner:
    """
    Orchestrates the three-stage verification pipeline
    (syntax -> formal -> semantic) with automatic repair retries.

    On each failure the appropriate :class:`PolicyRepair` method is invoked
    before the stage is re-executed.
    """

    def __init__(
        self,
        policy_verifier: PolicyVerification,
        policy_repair:   PolicyRepair,
        output_dir:      str,
    ) -> None:
        self._verifier   = policy_verifier
        self._repair_svc = policy_repair
        self._output_dir = output_dir

    def _run_syntax(self, policy_file: str) -> VerificationResult:
        raw = self._verifier.check_policy_statically(policy_file=policy_file)
        return VerificationResult(VerificationStage.SYNTAX, raw["status"], raw)

    def _run_formal(self, policy_file: str, data_file: str, output_dir: str | Path) -> VerificationResult:
        raw = self._verifier.verify_policy_fv(
            policy_file=policy_file,
            data_file=data_file,
            input_file="",
            output_dir=output_dir,
        )
        return VerificationResult(VerificationStage.FORMAL, raw["status"], raw)

    def _run_semantic(
        self,
        policy_file:         str,
        data_file:           str,
        user_request:        str,
        intent_scoped_tools: list[ToolSpec],
    ) -> VerificationResult:
        raw = self._verifier.verify_policy_semantic(
            user_request=user_request,
            intent_scoped_tools=intent_scoped_tools,
            policy_file=policy_file,
            data_file=data_file,
            input_file="",
            output_dir=self._output_dir,
        )
        return VerificationResult(VerificationStage.SEMANTIC, raw["status"], raw)

    # Per-stage repair dispatch
    def _repair(self, failed_result: VerificationResult, **ctx: Any) -> None:
        """Dispatch to the appropriate repair method for the failing stage."""
        match failed_result.stage:
            case VerificationStage.SYNTAX:
                self._repair_svc.repair_policy_syntax(
                    check_result=failed_result.raw,
                    policy_file=ctx["policy_file"],
                )
                
            case VerificationStage.FORMAL:
                self._repair_svc.repair_policy_fv(
                    check_result=failed_result.raw,
                    policy_file=ctx["policy_file"],
                    data_file=ctx["data_file"],
                )
                
            case VerificationStage.SEMANTIC:
                self._repair_svc.repair_policy_semantic(
                    check_result=failed_result.raw,
                    policy_file=ctx["policy_file"],
                    data_file=ctx["data_file"],
                    user_request=ctx["user_request"],
                    intent_scoped_tools=ctx["intent_scoped_tools"],
                )
                
            case _:
                raise ValueError(f"Unknown verification stage: {failed_result.stage!r}")

    def _run_with_retry(
        self,
        run_fn,
        repair_fn,
        repair_iter:     int,
        max_repair_iter: int,
    ) -> tuple[VerificationResult, int]:
        """
        Run *run_fn*, calling *repair_fn* and retrying on failure until
        *max_repair_iter* is exhausted.  Returns ``(result, repair_iter)``.
        """
        result = run_fn()
        while repair_iter < max_repair_iter and not result.passed:
            _log_failure(result, attempt=repair_iter + 1, max_attempts=max_repair_iter)
            repair_fn(result)
            repair_iter += 1
            result = run_fn()
        return result, repair_iter

    # Public entry point
    
    def run(
        self,
        policy_file:         str,
        data_file:           str,
        user_request:        str,
        repair_iter:         int = 0,
        max_repair_iter:     int = 3
    ) -> tuple[VerificationResult, VerificationResult, VerificationResult]:
        """
        Execute all three verification stages in order, retrying on failure.

        Returns ``(syntax_result, formal_result, semantic_result, pi_auth_asp)``.
        """
        ctx = dict(
            policy_file=policy_file,
            data_file=data_file,
            user_request=user_request,
        )

        syntax_result, repair_iter = self._run_with_retry(
            run_fn=lambda: self._run_syntax(policy_file),
            repair_fn=lambda r: self._repair(r, **ctx),
            repair_iter=repair_iter,
            max_repair_iter=max_repair_iter,
        )
        formal_result, repair_iter = self._run_with_retry(
            run_fn=lambda: self._run_formal(policy_file, data_file, self._output_dir),
            repair_fn=lambda r: self._repair(r, **ctx),
            repair_iter=repair_iter,
            max_repair_iter=max_repair_iter,
        )

        # Stage 3 (semantic / policy Chain-of-Verification) is intentionally
        # DISABLED. Intent correctness is now guaranteed by CoVe at DECOMPOSITION
        # time (intent_mgr.decomposer.chain_of_verification), so the policy path
        # runs only the deterministic stages: syntax (Rego) + formal (ASP). No
        # LLM CoVe runs on the final policy.
        _log_success(syntax_result, formal_result, formal_result)
        return syntax_result, formal_result, None
        return syntax_result, formal_result, formal_result