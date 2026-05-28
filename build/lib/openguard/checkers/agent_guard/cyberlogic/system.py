"""
cyberlogic/system.py
====================
The CyberlogicSystem class — central orchestrator for the multi-agent
authorization system.
"""

from __future__ import annotations

import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from ..engine.asp_engine import ClingoEngine, SolveResult
from . import crypto
from .audit import AuditLog
from .models import (
    ActionRequest,
    ActionResult,
    Delegation,
    DelegationType,
    Entity,
    EntityType,
    OutcomeType,
    Proof,
    new_id,
)
from .principals import Actor, Authority, Orchestrator, Principal
from ....utils.logging import OpenGuardLogger

_MODULE_TAG = {"module_tag": "AGENTGUARD-CyberlogicSystem"}
logger = OpenGuardLogger.get_logger()

_DEFAULT_RULES = str(Path(__file__).parent.parent / "rules" / "cyberlogic.lp")


class CyberlogicSystem:
    """
    Multi-agent authorization system with ASP-backed proof checking.
    """

    def __init__(
        self,
        asp_engine: ClingoEngine,
        rules_path: str = _DEFAULT_RULES,
    ) -> None:
        self._rules_path = rules_path
        self._audit = AuditLog()
        self.asp_engine = asp_engine

        # Registries
        self._entities:          Dict[str, Entity]     = {}
        self._principals:        Dict[str, Principal]  = {}
        self._public_keys:       Dict[str, str]        = {}
        self._delegations:       Dict[str, Delegation] = {}
        self._root_permissions:  List[Tuple[str, str]] = []
        self._suspended:         Set[str]              = set()

    # ==================================================================
    # Registration
    # ==================================================================

    def register_authority(self, authority: Authority) -> None:
        self._register_entity(authority)
        logger.info(
            "Registered Authority: %s (ID:'%s'|FP:'%s')",
            authority.name, authority.id, authority.fingerprint,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="entity_registered",
            actor_id=authority.id,
            details={"name": authority.name, "type": "authority",
                     "fingerprint": authority.fingerprint},
            outcome=OutcomeType.SUCCESS,
        )

    def register_orchestrator(self, orchestrator: Orchestrator) -> None:
        self._register_entity(orchestrator)
        logger.info(
            "Registered Orchestrator: %s (ID:'%s'|FP:'%s')",
            orchestrator.name, orchestrator.id, orchestrator.fingerprint,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="entity_registered",
            actor_id=orchestrator.id,
            details={"name": orchestrator.name, "type": "orchestrator",
                     "fingerprint": orchestrator.fingerprint},
            outcome=OutcomeType.SUCCESS,
        )

    def register_actor(self, actor: Actor) -> None:
        self._register_entity(actor)
        logger.info(
            "Registered Actor: %s (ID:'%s'|FP:'%s')",
            actor.name, actor.id, actor.fingerprint,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="entity_registered",
            actor_id=actor.id,
            details={"name": actor.name, "type": "actor",
                     "fingerprint": actor.fingerprint},
            outcome=OutcomeType.SUCCESS,
        )

    def _register_entity(self, principal: Principal) -> None:
        self._entities[principal.id]    = principal.entity
        self._public_keys[principal.id] = principal.public_key_hex
        self._principals[principal.id]  = principal

    def get_principal(self, id: str) -> Optional[Principal]:
        return self._principals.get(id)

    # ==================================================================
    # Root permissions
    # ==================================================================

    def add_root_permission(self, authority_id: str, permission: str) -> None:
        if authority_id not in self._entities:
            raise ValueError(f"Unknown authority: {authority_id!r}")
        ent = self._entities[authority_id]
        if ent.entity_type != EntityType.AUTHORITY:
            raise ValueError(f"{authority_id!r} is not an authority")
        self._root_permissions.append((authority_id, permission))
        logger.info(
            "Root permission granted: %s -> %s", authority_id, permission,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="root_permission_added",
            actor_id=authority_id,
            details={"permission": permission},
            outcome=OutcomeType.SUCCESS,
        )

    # ==================================================================
    # Delegations
    # ==================================================================

    def record_delegation(
        self, delegation: Delegation, granter: Principal
    ) -> bool:
        """
        Validate and record a signed delegation.
        Returns True on success, False on failure.
        """
        granter_pub = self._public_keys.get(delegation.granter_id)
        if granter_pub is None:
            logger.error(
                "record_delegation: unknown granter %r",
                delegation.granter_id, extra=_MODULE_TAG,
            )
            self._audit.record(
                entry_type="delegation_recorded",
                actor_id=delegation.granter_id,
                details=delegation.to_dict(),
                outcome=OutcomeType.ERROR,
            )
            return False

        if not crypto.verify(
            granter_pub,
            delegation.canonical_bytes(),
            delegation.granter_signature,
        ):
            logger.error(
                "record_delegation: invalid signature on delegation %s",
                delegation.id, extra=_MODULE_TAG,
            )
            self._audit.record(
                entry_type="delegation_recorded",
                actor_id=delegation.granter_id,
                details={**delegation.to_dict(), "error": "invalid_signature"},
                outcome=OutcomeType.ERROR,
            )
            return False

        if delegation.grantee_id not in self._entities:
            logger.error(
                "record_delegation: unknown grantee %r",
                delegation.grantee_id, extra=_MODULE_TAG,
            )
            return False

        self._delegations[delegation.id] = delegation
        logger.info(
            "Delegation recorded: %s -> %s (perm=%s, id=%s)",
            delegation.granter_id, delegation.grantee_id,
            delegation.permission, delegation.id,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="delegation_recorded",
            actor_id=delegation.granter_id,
            details=delegation.to_dict(),
            outcome=OutcomeType.SUCCESS,
            signatures={delegation.granter_id: delegation.granter_signature},
        )
        return True

    def revoke_delegation(
        self, delegation_id: str, revoker: Principal
    ) -> bool:
        if delegation_id not in self._delegations:
            logger.error(
                "revoke_delegation: unknown delegation %r",
                delegation_id, extra=_MODULE_TAG,
            )
            return False

        deleg = self._delegations[delegation_id]
        revoker_entity = self._entities.get(revoker.id)
        is_granter = deleg.granter_id == revoker.id
        is_root_authority = (
            revoker_entity is not None
            and revoker_entity.entity_type == EntityType.AUTHORITY
        )
        if not (is_granter or is_root_authority):
            logger.warning(
                "revoke_delegation: %r not authorised to revoke %s",
                revoker.id, delegation_id, extra=_MODULE_TAG,
            )
            return False

        deleg.revoked = True
        deleg.revocation_sig = revoker.sign(deleg.revocation_canonical_bytes())
        logger.info(
            "Delegation %s revoked by %r", delegation_id, revoker.id,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="delegation_revoked",
            actor_id=revoker.id,
            details={"delegation_id": delegation_id,
                     "grantee_id": deleg.grantee_id,
                     "permission": deleg.permission},
            outcome=OutcomeType.SUCCESS,
            signatures={revoker.id: deleg.revocation_sig},
        )
        return True

    # ==================================================================
    # Agent suspension
    # ==================================================================

    def suspend_agent(self, agent_id: str, authority: Authority) -> None:
        self._suspended.add(agent_id)
        logger.info(
            "Agent %r suspended by %r", agent_id, authority.id,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="agent_suspended",
            actor_id=authority.id,
            details={"agent_id": agent_id},
            outcome=OutcomeType.SUCCESS,
        )

    def unsuspend_agent(self, agent_id: str, authority: Authority) -> None:
        self._suspended.discard(agent_id)
        logger.info(
            "Agent %r unsuspended by %r", agent_id, authority.id,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="agent_unsuspended",
            actor_id=authority.id,
            details={"agent_id": agent_id},
            outcome=OutcomeType.SUCCESS,
        )

    # ==================================================================
    # Action execution (the main gate)
    # ==================================================================

    def execute_action(
        self,
        agent: Actor,
        permission: str,
        payload: Dict[str, Any],
        delegation_chain: Optional[List[Delegation]] = None,
        extra_context: Optional[str] = None,
    ) -> ActionResult:
        logger.info(
            "execute_action: agent=%r permission=%r",
            agent.id, permission, extra=_MODULE_TAG,
        )

        if delegation_chain is None:
            delegation_chain = self._discover_chain(agent.id, permission)

        proof = agent.build_proof(permission, delegation_chain)

        request = ActionRequest(
            id=new_id("req_"),
            agent_id=agent.id,
            action=f"act:{permission}",
            permission_claimed=permission,
            payload=payload,
            proof_id=proof.id,
            agent_signature="",
        )
        request.agent_signature = agent.sign(request.canonical_bytes())

        agent_pub = self._public_keys.get(agent.id)
        if agent_pub is None:
            return self._denied(request, proof, "Agent not registered in system")
        if not crypto.verify(
            agent_pub, request.canonical_bytes(), request.agent_signature
        ):
            return self._error(request, proof, "Agent signature verification failed")

        solve_result = self._run_solver(
            extra_proof=proof,
            extra_delegations=delegation_chain,
            extra_context=extra_context,
        )

        if not solve_result.is_satisfiable:
            return self._denied(
                request, proof,
                f"Integrity constraint violated: {solve_result.constraint_violations}",
                solve_result,
            )

        proof_holds = solve_result.holds("proof_valid", proof.id, agent.id, permission)
        if not proof_holds:
            denial = self._build_denial_reason(agent.id, permission, solve_result)
            return self._denied(request, proof, denial, solve_result)

        chain_explanation = self._explain_chain(delegation_chain)
        result = ActionResult(
            request_id=request.id,
            outcome=OutcomeType.SUCCESS,
            message=f"Action authorised: agent {agent.id!r} may perform {permission!r}",
            proof_valid=True,
            chain_explanation=chain_explanation,
            asp_model_facts=solve_result.raw_atoms[:30],
        )
        self._audit.record(
            entry_type="action_executed",
            actor_id=agent.id,
            details={
                "request": request.to_dict(),
                "proof": proof.to_dict(),
                "chain": chain_explanation,
            },
            outcome=OutcomeType.SUCCESS,
            signatures={agent.id: request.agent_signature},
        )
        logger.info(
            "Action AUTHORISED: %r / %r", agent.id, permission,
            extra=_MODULE_TAG,
        )
        return result

    # ==================================================================
    # Authorization query (read-only)
    # ==================================================================

    def query_authorization(self, agent_id: str, permission: str) -> bool:
        solve_result = self._run_solver()
        return solve_result.holds("can_act", agent_id, permission)

    def list_agent_permissions(self, agent_id: str) -> List[str]:
        solve_result = self._run_solver()
        return [
            args[1]
            for (pred, args) in solve_result.atoms
            if pred == "can_act" and args[0] == agent_id
        ]

    # ==================================================================
    # ASP solver
    # ==================================================================

    def _run_solver(
        self,
        extra_proof: Optional[Proof] = None,
        extra_delegations: Optional[List[Delegation]] = None,
        extra_context: Optional[str] = None,
    ) -> SolveResult:
        facts: List[str] = []

        for entity in self._entities.values():
            facts.append(entity.to_asp_fact())
        for auth_id, perm in self._root_permissions:
            facts.append(f'root_permission("{auth_id}", "{perm}").')
        for deleg in self._delegations.values():
            facts.extend(deleg.to_asp_facts())
        for agent_id in self._suspended:
            facts.append(f'suspended("{agent_id}").')

        if extra_delegations:
            for d in extra_delegations:
                if d.id not in self._delegations:
                    facts.extend(d.to_asp_facts())
        if extra_proof:
            facts.append(extra_proof.to_asp_fact())
        if extra_context:
            facts.append(extra_context)

        self.asp_engine.add_facts(facts)
        result = self.asp_engine.solve()
        logger.debug(
            "Solver: sat=%s atoms=%d",
            result.is_satisfiable, len(result.atoms),
            extra=_MODULE_TAG,
        )
        return result

    # ==================================================================
    # Chain discovery
    # ==================================================================

    def _discover_chain(self, agent_id: str, permission: str) -> List[Delegation]:
        by_granter: Dict[str, List[Delegation]] = {}
        for deleg in self._delegations.values():
            if deleg.revoked or deleg.permission != permission:
                continue
            by_granter.setdefault(deleg.granter_id, []).append(deleg)

        roots = {
            auth_id
            for auth_id, perm in self._root_permissions
            if perm == permission
        }

        if agent_id in roots:
            return []

        queue: deque = deque([(root, []) for root in roots])
        visited: Set[str] = set(roots)

        while queue:
            node, chain = queue.popleft()
            for deleg in by_granter.get(node, []):
                if deleg.grantee_id == agent_id:
                    return chain + [deleg]
                if deleg.grantee_id not in visited:
                    visited.add(deleg.grantee_id)
                    queue.append((deleg.grantee_id, chain + [deleg]))

        return []

    # ==================================================================
    # Result helpers
    # ==================================================================

    def _denied(
        self,
        request: ActionRequest,
        proof: Proof,
        reason: str,
        solve_result: Optional[SolveResult] = None,
    ) -> ActionResult:
        logger.warning(
            "Action DENIED: %r / %r — %s",
            request.agent_id, request.permission_claimed, reason,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="action_denied",
            actor_id=request.agent_id,
            details={
                "request_id": request.id,
                "permission": request.permission_claimed,
                "reason": reason,
                "proof_id": proof.id,
            },
            outcome=OutcomeType.DENIED,
            signatures={request.agent_id: request.agent_signature},
        )
        return ActionResult(
            request_id=request.id,
            outcome=OutcomeType.DENIED,
            message=f"DENIED — {reason}",
            proof_valid=False,
            chain_explanation=[],
            asp_model_facts=solve_result.raw_atoms[:20] if solve_result else [],
        )

    def _error(
        self, request: ActionRequest, proof: Proof, reason: str
    ) -> ActionResult:
        logger.error(
            "Action ERROR: %r / %r — %s",
            request.agent_id, request.permission_claimed, reason,
            extra=_MODULE_TAG,
        )
        self._audit.record(
            entry_type="action_error",
            actor_id=request.agent_id,
            details={"reason": reason, "request_id": request.id},
            outcome=OutcomeType.ERROR,
        )
        return ActionResult(
            request_id=request.id,
            outcome=OutcomeType.ERROR,
            message=f"ERROR — {reason}",
            proof_valid=False,
            chain_explanation=[],
        )

    def _build_denial_reason(
        self, agent_id: str, permission: str, result: SolveResult
    ) -> str:
        if agent_id in self._suspended:
            return f"Agent {agent_id!r} is suspended"
        if not any(
            d.grantee_id == agent_id and d.permission == permission
            for d in self._delegations.values()
        ):
            return (
                f"No delegation found for agent {agent_id!r} "
                f"/ permission {permission!r}"
            )
        revoked = [
            d for d in self._delegations.values()
            if d.grantee_id == agent_id
            and d.permission == permission
            and d.revoked
        ]
        if revoked:
            return (
                f"All relevant delegations are revoked: "
                f"{[d.id for d in revoked]}"
            )
        return (
            f"ASP solver could not establish proof for "
            f"{agent_id!r} / {permission!r}"
        )

    def _explain_chain(self, chain: List[Delegation]) -> List[str]:
        lines: List[str] = []
        for deleg in chain:
            granter_name = self._entities.get(
                deleg.granter_id,
                Entity(
                    id=deleg.granter_id, name=deleg.granter_id,
                    entity_type=EntityType.ACTOR, public_key_hex="",
                ),
            ).name
            grantee_name = self._entities.get(
                deleg.grantee_id,
                Entity(
                    id=deleg.grantee_id, name=deleg.grantee_id,
                    entity_type=EntityType.ACTOR, public_key_hex="",
                ),
            ).name
            lines.append(
                f"  {granter_name!r} --[{deleg.permission} / "
                f"{deleg.delegation_type.value}]--> "
                f"{grantee_name!r}  (id={deleg.id[:12]}…)"
            )
        return lines

    # ==================================================================
    # Audit access
    # ==================================================================

    @property
    def audit(self) -> AuditLog:
        return self._audit

    # ==================================================================
    # Public entity accessors
    # ==================================================================

    def get_all_entities(self) -> List[Dict[str, Any]]:
        """Return all registered entities serialised as dicts."""
        return [e.to_dict() for e in self._entities.values()]

    def get_all_entity_models(self) -> List[Entity]:
        """Return all registered Entity dataclass objects (not dicts)."""
        return list(self._entities.values())   # FIX: was list(self._entities) → keys only

    # ==================================================================
    # Diagnostics
    # ==================================================================

    def debug_asp_facts(self) -> List[str]:
        facts: List[str] = []
        for entity in self._entities.values():
            facts.append(entity.to_asp_fact())
        for auth_id, perm in self._root_permissions:
            facts.append(f'root_permission("{auth_id}", "{perm}").')
        for deleg in self._delegations.values():
            facts.extend(deleg.to_asp_facts())
        for agent_id in self._suspended:
            facts.append(f'suspended("{agent_id}").')
        return facts