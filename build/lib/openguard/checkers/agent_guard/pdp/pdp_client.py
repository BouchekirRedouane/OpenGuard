"""Policy Decision Point (PDP) Client Module"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from pathlib import Path
from typing import Any, Dict, Optional, List

from ....utils.logging import OpenGuardLogger
from ..utils import show_spinner
from ..engine.policy_engine import PolicyEngine
from ..policy.constraint_registry import CONSTRAINT_REGISTRY
from ..policy.data_policy_mgr import PolicyDataManager
from ..tool_mgr.tool_descriptor import ToolCall, ToolRegistry
from ..intent_mgr.catalogs import Catalogs
from .opa_tools_input import build_opa_input_str


# Hard ceiling for any pre-flight handler. A slow external service must
# not block the agent. Timeouts are treated as deny (fail-safe).
_PREFLIGHT_TIMEOUT_SECONDS = 2.0


class PDPClient:
    def __init__(self, policy_engine: PolicyEngine) -> None:
        self.policy_engine = policy_engine
        self._logger = OpenGuardLogger.get_logger()

    @show_spinner("PDP evaluating action (tool call)")
    def evaluate(
        self,
        policy_path: str | Path,
        data_path: str | Path,
        tool_name: str,
        tool_args: Dict[str, Any],
        query: str,
        registry: ToolRegistry,
        catalogs: Catalogs,
        serving_atomic_id: Optional[str] = None,          # NEW
        completed_atomics: Optional[List[str]] = None,    # NEW
        data_labels: Optional[Dict[str, Any]] = None,     # IFC: per-call taint
        flow_policy: Optional[Dict[str, Any]] = None,     # IFC: static config
        output_dir: str | Path = "generated",
        *,
        policy_data_manager: Optional[PolicyDataManager] = None,
        actor: Optional[str] = None,
        actor_country: Optional[str] = None,
        execution_mode: Optional[str] = None,
        target_env: Optional[str] = None,
        approval_token: Optional[str] = None,
        second_approver: Optional[str] = None,
        audit_log_id: Optional[str] = None,
        redaction_applied: Optional[bool] = None,
        rollback_plan_id: Optional[str] = None,
        mfa_assertion: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:

        if self.policy_engine is None:
            self._logger.warning(
                "No PDP backend configured; defaulting to deny",
                extra={"module_tag": "PDP_CLIENT"},
            )
            return {"allow": False}

        try:
            preflight_results = self._run_preflight(
                policy_data_manager=policy_data_manager,
                tool_name=tool_name,
                tool_args=tool_args,
                actor=actor,
            )

            input_str = build_opa_input_str(
                tool_name=tool_name,
                tool_args=tool_args,
                registry=registry,
                catalogs=catalogs,
                serving_atomic_id=serving_atomic_id,      # NEW
                completed_atomics=completed_atomics,      # NEW
                data_labels=data_labels,                  # IFC
                flow_policy=flow_policy,                  # IFC
                actor=actor,
                actor_country=actor_country,
                execution_mode=execution_mode,
                target_env=target_env,
                approval_token=approval_token,
                second_approver=second_approver,
                audit_log_id=audit_log_id,
                redaction_applied=redaction_applied,
                rollback_plan_id=rollback_plan_id,
                mfa_assertion=mfa_assertion,
                preflight_results=preflight_results,
                policy_data_manager=policy_data_manager,
            )

            decision = self.policy_engine.evaluate(
                policy_files=[Path(policy_path)],
                data_files=[Path(data_path)],
                input_str=input_str,
                query=query,
                output_dir=Path(output_dir),
            )

            if decision is None:
                self._logger.warning(
                    "Backend returned None; defaulting to deny",
                    extra={"module_tag": "AGENTGUARD-PDP_CLIENT"},
                )
                return {"allow": False}
            return decision

        except Exception as e:
            self._logger.error(
                f"Error evaluating PDP: {e}",
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT"},
            )
            return {"allow": False}

    # ------------------------------------------------------------------
    # Pre-flight dispatcher
    # ------------------------------------------------------------------

    def _run_preflight(
        self,
        policy_data_manager: Optional[PolicyDataManager],
        tool_name: str,
        tool_args: Dict[str, Any],
        actor: Optional[str],
    ) -> Dict[str, Dict[str, Any]]:
        """Execute every required-constraint's pre-flight handler under a
        hard timeout. Returns {constraint_id: {satisfied, reason}}.

        Handlers that error or time out are treated as deny (fail-safe)."""
        results: Dict[str, Dict[str, Any]] = {}
        if policy_data_manager is None:
            return results

        tool_call = ToolCall(name=tool_name, args=tool_args or {})
        context = {"actor": actor}

        for c in policy_data_manager.constraints_needing_preflight():
            cid = c.get("_id")
            kind = CONSTRAINT_REGISTRY.get(c.get("kind", ""))
            if cid is None or kind is None or kind.preflight_handler is None:
                continue

            try:
                with ThreadPoolExecutor(max_workers=1) as ex:
                    future = ex.submit(
                        kind.preflight_handler, c.get("spec", {}), tool_call, context
                    )
                    result = future.result(timeout=_PREFLIGHT_TIMEOUT_SECONDS)
            except FuturesTimeout:
                result = {
                    "satisfied": False,
                    "reason": f"pre-flight timed out after {_PREFLIGHT_TIMEOUT_SECONDS}s",
                }
            except Exception as e:
                result = {
                    "satisfied": False,
                    "reason": f"handler raised: {e!r}",
                }

            results[cid] = result
            self._logger.info(
                "preflight kind=%s id=%s satisfied=%s reason=%s",
                c.get("kind"), cid, result.get("satisfied"), result.get("reason"),
                extra={"module_tag": "AGENTGUARD-PDP_CLIENT"},
            )

        return results