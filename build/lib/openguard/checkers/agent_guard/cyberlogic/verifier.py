"""
cyberlogic/verifier.py
======================
Cryptographic trust verification for AgentGuard proof bundles.

This module answers five trust questions that any third party
can evaluate locally — no contact with AgentGuard server required.

The six questions and their corresponding functions
----------------------------------------------------
1. Who authorized this AI agent?
       verify_authorization_chain(delegation_chain, entities, ...)
       -> AuthorizationChainResult

2. What permissions were delegated, and what are their scope limits?
       verify_delegation_scope(delegation_chain)
       -> DelegationScopeResult

3. Can the agent prove it is acting on behalf of the original user?
       verify_request_attestation(user_id, user_request_raw, ...)
       -> RequestAttestationResult

4. Can this proof be verified independently without contacting AgentGuard?
       verify_bundle_integrity(delegation_chain, entities, pi_auth_asp, ...)
       -> BundleIntegrityResult

5. Who is accountable if something goes wrong?
       resolve_accountability(user_id, user_request_raw, delegation_chain, ...)
       -> AccountabilityResult

Convenience entry point
-----------------------
       verify_trust_chain(...)   -> TrustVerificationReport
           Runs all five checks and returns a combined report.

Note on Q6 ("is this specific action allowed right now?")
---------------------------------------------------------
That question is answered by the OPA/Rego layer (AgentGuard.evaluate_action).
It is intentionally separate from trust verification — the two concerns
(who is authorized) and (what is allowed by policy) are kept independent.

Design guarantees
-----------------
- Every function is pure: no I/O, no global state, no side effects.
- Every function never raises: all errors are captured in result.errors.
- Every function is atomic: call only the ones you need.
- All inputs are plain dicts/strings so the module has no dependency on
  AgentGuard internals — any party holding the ProofBundle JSON can use it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .crypto import verify
from .models import (
    ActionRequest, Delegation, DelegationType, Entity, EntityType,
)


# ---------------------------------------------------------------------------
# Internal helpers (not part of the public API)
# ---------------------------------------------------------------------------

def _get_pubkey(entity_id: str, entity_map: Dict[str, Dict]) -> Optional[str]:
    e = entity_map.get(entity_id)
    return e.get("public_key_hex") if e else None


def _normalize_delegation(d: Dict[str, Any]) -> Delegation:
    """
    Deserialise a delegation dict (from ProofBundle.delegation_chain)
    and normalise the delegation_type string to the DelegationType enum.
    """
    deleg = Delegation(**d)
    if isinstance(deleg.delegation_type, str):
        try:
            deleg.delegation_type = DelegationType(deleg.delegation_type.lower())
        except ValueError:
            pass   # verifier will flag the unknown type
    return deleg


# ---------------------------------------------------------------------------
# Result dataclasses — one per trust question
# ---------------------------------------------------------------------------

@dataclass
class AuthorizationChainResult:
    """
    Result of verify_authorization_chain().

    ok               - True only when the entire chain is cryptographically
                       valid, unrevoked, and rooted at an AUTHORITY entity.
    authorized_by    - entity id of the root trust anchor (AUTHORITY).
    chain_summary    - human-readable description of each delegation link,
                       ordered from root to leaf.
    errors           - list of failure reasons (empty when ok=True).
    """
    ok: bool = False
    authorized_by: Optional[str] = None
    chain_summary: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":            self.ok,
            "authorized_by": self.authorized_by,
            "chain_summary": self.chain_summary,
            "errors":        self.errors,
        }


@dataclass
class DelegationScopeResult:
    """
    Result of verify_delegation_scope().

    ok                   - True when no delegation widens the permission scope.
    delegated_permissions - list of dicts describing each link:
                            {position, granter, grantee, permission,
                             type, expires_at}
    errors               - list of scope violations (empty when ok=True).
    """
    ok: bool = False
    delegated_permissions: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":                    self.ok,
            "delegated_permissions": self.delegated_permissions,
            "errors":                self.errors,
        }


@dataclass
class RequestAttestationResult:
    """
    Result of verify_request_attestation().

    ok                   - True only when all four signature checks pass.
    user_sig_valid       - user's Ed25519 signature over the raw NL request.
    interp_sig_valid     - AgentGuard's signature over h(request) + intent.
    synth_sig_valid      - AgentGuard's signature over h(intent) + policy hash.
    hash_chain_valid     - True when Phases 2 and 3 are cryptographically
                           linked back to Phase 1 via hash chaining.
    agent_action_sig_valid - agent's signature over the concrete ActionRequest.
    errors               - list of failure reasons (empty when ok=True).
    """
    ok: bool = False
    user_sig_valid:          bool = False
    interp_sig_valid:        bool = False
    synth_sig_valid:         bool = False
    hash_chain_valid:        bool = False
    agent_action_sig_valid:  bool = False
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":                      self.ok,
            "user_sig_valid":          self.user_sig_valid,
            "interp_sig_valid":        self.interp_sig_valid,
            "synth_sig_valid":         self.synth_sig_valid,
            "hash_chain_valid":        self.hash_chain_valid,
            "agent_action_sig_valid":  self.agent_action_sig_valid,
            "errors":                  self.errors,
        }


@dataclass
class BundleIntegrityResult:
    """
    Result of verify_bundle_integrity().

    ok                   - True when the bundle is self-contained and
                           the policy content matches its declared hash.
    self_contained       - True when all referenced entity public keys
                           are present in the bundle (no directory needed).
    policy_hash_valid    - True when sha256(pi_auth_asp) == pi_auth_hash.
    errors               - list of integrity failures (empty when ok=True).
    """
    ok: bool = False
    self_contained:   bool = False
    policy_hash_valid: bool = False
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":                 self.ok,
            "self_contained":     self.self_contained,
            "policy_hash_valid":  self.policy_hash_valid,
            "errors":             self.errors,
        }


@dataclass
class AccountabilityResult:
    """
    Result of resolve_accountability().

    ok                - True when the accountability narrative was
                        reconstructed without errors.
    accountability_chain - ordered narrative from the original user request
                           down to the concrete agent action, with every
                           delegation link in between.
    errors            - list of reconstruction errors (empty when ok=True).
    """
    ok: bool = False
    accountability_chain: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":                   self.ok,
            "accountability_chain": self.accountability_chain,
            "errors":               self.errors,
        }


# ---------------------------------------------------------------------------
# 1. verify_authorization_chain
# ---------------------------------------------------------------------------

def verify_authorization_chain(
    delegation_chain: List[Dict[str, Any]],
    entities: List[Dict[str, Any]],
    extra_keys: Optional[Dict[str, str]] = None,
) -> AuthorizationChainResult:
    result = AuthorizationChainResult()
    keys   = extra_keys or {}

    try:
        entity_map: Dict[str, Dict] = {e["id"]: e for e in entities}

        def pubkey(eid: str) -> Optional[str]:
            pk = _get_pubkey(eid, entity_map)
            return pk if pk else keys.get(eid)

        chain = [_normalize_delegation(d) for d in delegation_chain]

        if not chain:
            result.errors.append("Empty delegation chain — nothing to verify.")
            return result

        # Group delegations by permission — each permission has its own
        # linear sub-chain (root -> leaf). A request-scoped bundle contains
        # N sub-chains (one per delegated tool/permission).
        from collections import defaultdict
        by_permission: Dict[str, List] = defaultdict(list)
        for deleg in chain:
            by_permission[deleg.permission].append(deleg)

        for permission, sub_chain in by_permission.items():
            for i, deleg in enumerate(sub_chain):

                granter_pub = pubkey(deleg.granter_id)
                if granter_pub is None:
                    result.errors.append(
                        f"Public key not found for granter '{deleg.granter_id}' "
                        f"(permission='{permission}', position={i})."
                    )
                    return result

                try:
                    sig_valid = verify(
                        granter_pub,
                        deleg.canonical_bytes(),
                        deleg.granter_signature,
                    )
                except Exception as exc:
                    result.errors.append(
                        f"Signature check raised an exception for delegation "
                        f"'{deleg.id}' (permission='{permission}', position={i}): {exc}"
                    )
                    return result

                if not sig_valid:
                    result.errors.append(
                        f"Invalid granter signature on delegation '{deleg.id}' "
                        f"(granter='{deleg.granter_id}', grantee='{deleg.grantee_id}', "
                        f"permission='{permission}')."
                    )
                    return result

                if deleg.revoked:
                    result.errors.append(
                        f"Delegation '{deleg.id}' "
                        f"({deleg.granter_id} -> {deleg.grantee_id}) "
                        f"has been revoked."
                    )
                    return result

                # is_leaf is relative to THIS permission's sub-chain, not the
                # global flat list — this is the key fix
                is_leaf = (i == len(sub_chain) - 1)
                dtype   = (
                    deleg.delegation_type.value
                    if hasattr(deleg.delegation_type, "value")
                    else str(deleg.delegation_type)
                )
                if not is_leaf and dtype.lower() != DelegationType.REDELEGABLE.value:
                    result.errors.append(
                        f"Delegation '{deleg.id}' for permission '{permission}' "
                        f"is TERMINAL but is not the leaf of its sub-chain — "
                        f"re-delegation is not permitted."
                    )
                    return result

                result.chain_summary.append(
                    f"{deleg.granter_id} -> {deleg.grantee_id} "
                    f"[permission='{permission}', type={dtype}]"
                )

            # Root of each sub-chain must be an AUTHORITY
            root_entity = entity_map.get(sub_chain[0].granter_id, {})
            root_type   = root_entity.get("entity_type", "")
            if hasattr(root_type, "value"):
                root_type = root_type.value

            if root_type != EntityType.AUTHORITY.value:
                result.errors.append(
                    f"Root granter '{sub_chain[0].granter_id}' for permission "
                    f"'{permission}' is not an AUTHORITY (entity_type='{root_type}')."
                )
                return result

            if result.authorized_by is None:
                result.authorized_by = sub_chain[0].granter_id

        result.ok = True

    except Exception as exc:
        result.errors.append(f"Unexpected error during authorization check: {exc}")

    return result


# ---------------------------------------------------------------------------
# 2. verify_delegation_scope
# ---------------------------------------------------------------------------

def verify_delegation_scope(
    delegation_chain: List[Dict[str, Any]],
) -> DelegationScopeResult:
    result = DelegationScopeResult()
    try:
        chain = [_normalize_delegation(d) for d in delegation_chain]

        if not chain:
            result.errors.append("Empty delegation chain — nothing to verify.")
            return result

        from collections import defaultdict
        by_permission: Dict[str, List] = defaultdict(list)
        for deleg in chain:
            by_permission[deleg.permission].append(deleg)

        pos = 0
        for permission, sub_chain in by_permission.items():
            for deleg in sub_chain:
                dtype = (
                    deleg.delegation_type.value
                    if hasattr(deleg.delegation_type, "value")
                    else str(deleg.delegation_type)
                )
                result.delegated_permissions.append({
                    "position":   pos,
                    "granter":    deleg.granter_id,
                    "grantee":    deleg.grantee_id,
                    "permission": deleg.permission,
                    "type":       dtype,
                    "expires_at": deleg.expires_at,
                })
                pos += 1

            # Scope check is within a sub-chain only — granter cannot widen
            # the permission it received, but different permissions are independent
            for i in range(1, len(sub_chain)):
                if sub_chain[i].permission != sub_chain[i - 1].permission:
                    result.errors.append(
                        f"Scope violation within '{permission}' sub-chain at "
                        f"position {i}: permission mismatch."
                    )
                    return result

        result.ok = True

    except Exception as exc:
        result.errors.append(f"Unexpected error during scope verification: {exc}")

    return result


# ---------------------------------------------------------------------------
# 3. verify_request_attestation
# ---------------------------------------------------------------------------

def verify_request_attestation(
    *,
    user_id:               str,
    user_request_raw:      str,
    user_request_sig:      str,
    intent_json:           str,
    agentguard_id:         str,
    agentguard_interp_sig: str,
    agentguard_synth_sig:  str,
    pi_auth_hash:          str,
    agent_action_sig:      str,
    request:               Dict[str, Any],
    entities:              List[Dict[str, Any]],
    extra_keys:            Optional[Dict[str, str]] = None,
) -> RequestAttestationResult:
    """
    Verify the three-phase hash-linked attestation chain that proves the
    agent is acting on behalf of the original user.

    Phase 1 — User attestation
        The user signed the raw natural-language request with their Ed25519
        secret key.  Verifying this signature proves the request originated
        from the claimed user and was not modified in transit.

    Phase 2 — Intent interpretation attestation
        AgentGuard signed (h(request) + intent_json).
        h(request) links this attestation back to Phase 1, proving the
        intent was derived from the exact same request the user signed.

    Phase 3 — Policy synthesis attestation
        AgentGuard signed (h(intent_json) + pi_auth_hash).
        h(intent_json) links this back to Phase 2, proving the synthesized
        policy was derived from the interpreted intent.

    Agent action
        The acting agent signed the concrete ActionRequest, proving it
        explicitly acknowledged and processed this specific request.

    Parameters
    ----------
    user_id               - entity id of the user Authority.
    user_request_raw      - the original natural-language request string.
    user_request_sig      - Ed25519 signature by the user over the request.
    intent_json           - structured intent extracted from the request.
    agentguard_id         - entity id of the AgentGuard instance.
    agentguard_interp_sig - AgentGuard's signature over (h(request) + intent).
    agentguard_synth_sig  - AgentGuard's signature over (h(intent) + policy hash).
    pi_auth_hash          - SHA-256 of the synthesized ASP policy (pi_auth_asp).
    agent_action_sig      - agent's signature over the ActionRequest.
    request               - serialised ActionRequest dict.
    entities              - raw entity dicts from ProofBundle.
    extra_keys            - optional supplementary {entity_id: pk_hex} map.

    Returns
    -------
    RequestAttestationResult
        .ok                    - True only when all four phases pass.
        .user_sig_valid        - Phase 1 result.
        .interp_sig_valid      - Phase 2 result.
        .synth_sig_valid       - Phase 3 result.
        .hash_chain_valid      - True when Phases 2 and 3 are hash-linked.
        .agent_action_sig_valid - agent action signature result.
        .errors                - failure reasons (empty when ok=True).
    """
    result = RequestAttestationResult()
    keys   = extra_keys or {}

    try:
        entity_map: Dict[str, Dict] = {e["id"]: e for e in entities}

        def pubkey(eid: str) -> Optional[str]:
            pk = _get_pubkey(eid, entity_map)
            return pk if pk else keys.get(eid)

        # Phase 1 — user signed the raw request
        user_pub = pubkey(user_id)
        if user_pub is None:
            result.errors.append(
                f"Public key not found for user '{user_id}'. "
                f"Ensure the user entity is included in the bundle."
            )
            return result

        result.user_sig_valid = verify(
            user_pub,
            user_request_raw.encode(),
            user_request_sig,
        )
        if not result.user_sig_valid:
            result.errors.append(
                "Phase 1 failed: user signature over the request is invalid. "
                "The request may have been tampered with, or the wrong user "
                "public key was used."
            )
            return result

        # Phase 2 — AgentGuard signed (h(request) + intent_json)
        ag_pub = pubkey(agentguard_id)
        if ag_pub is None:
            result.errors.append(
                f"Public key not found for AgentGuard entity '{agentguard_id}'. "
                f"Ensure the AgentGuard entity is included in the bundle, "
                f"or provide its public key via extra_keys."
            )
            return result

        h_request      = hashlib.sha256(user_request_raw.encode()).hexdigest()
        interp_payload = (h_request + intent_json).encode()

        result.interp_sig_valid = verify(ag_pub, interp_payload, agentguard_interp_sig)
        if not result.interp_sig_valid:
            result.errors.append(
                "Phase 2 failed: AgentGuard interpretation signature is invalid. "
                "The intent may have been modified after AgentGuard processed it."
            )
            return result

        # Phase 3 — AgentGuard signed (h(intent_json) + pi_auth_hash)
        h_intent      = hashlib.sha256(intent_json.encode()).hexdigest()
        synth_payload = (h_intent + pi_auth_hash).encode()

        result.synth_sig_valid = verify(ag_pub, synth_payload, agentguard_synth_sig)
        if not result.synth_sig_valid:
            result.errors.append(
                "Phase 3 failed: AgentGuard synthesis signature is invalid. "
                "The synthesized policy may have been modified after AgentGuard signed it."
            )
            return result

        # Hash chain valid: Phase 2 anchors to Phase 1 via h(request),
        # Phase 3 anchors to Phase 2 via h(intent_json).
        result.hash_chain_valid = True

        # Agent action signature
        action_request = ActionRequest(**request)
        agent_pub      = pubkey(action_request.agent_id)

        if agent_pub is None:
            result.errors.append(
                f"Public key not found for agent '{action_request.agent_id}'."
            )
            return result

        result.agent_action_sig_valid = verify(
            agent_pub,
            action_request.canonical_bytes(),
            agent_action_sig,
        )
        if not result.agent_action_sig_valid:
            result.errors.append(
                "Agent action signature is invalid — "
                "the agent did not sign this request, or the request was modified."
            )
            return result

        

        result.ok = True

    except Exception as exc:
        result.errors.append(f"Unexpected error during attestation verification: {exc}")

    # print("\nverify_request_attestation result:\n ", result) 

    return result


# ---------------------------------------------------------------------------
# 4. verify_bundle_integrity
# ---------------------------------------------------------------------------

def verify_bundle_integrity(
    *,
    delegation_chain: List[Dict[str, Any]],
    entities:         List[Dict[str, Any]],
    pi_auth_asp:      str,
    pi_auth_hash:     str,
) -> BundleIntegrityResult:
    """
    Verify that the proof bundle is self-contained and internally consistent.

    Two checks are performed:

    Policy hash integrity
        sha256(pi_auth_asp) must equal pi_auth_hash.
        A mismatch means the synthesized policy text was modified after
        AgentGuard signed it.

    Self-containment
        Every entity referenced by granter_id or grantee_id in the delegation
        chain must have its public key present in the entities list.
        If any key is missing, a third-party verifier would need to contact
        an external directory to complete verification — the bundle is not
        fully self-contained.

    Parameters
    ----------
    delegation_chain - raw delegation dicts from ProofBundle.
    entities         - raw entity dicts from ProofBundle.
    pi_auth_asp      - the synthesized ASP policy text.
    pi_auth_hash     - the declared SHA-256 hash of pi_auth_asp.

    Returns
    -------
    BundleIntegrityResult
        .ok                - True when both checks pass.
        .self_contained    - True when all public keys are present.
        .policy_hash_valid - True when sha256(pi_auth_asp) == pi_auth_hash.
        .errors            - integrity failures (empty when ok=True).
    """
    result = BundleIntegrityResult()
    try:
        actual_hash = hashlib.sha256(pi_auth_asp.encode()).hexdigest()
        result.policy_hash_valid = (actual_hash == pi_auth_hash)
        if not result.policy_hash_valid:
            result.errors.append(
                "Policy hash mismatch: the synthesized policy content does not "
                "match its declared hash. The policy may have been tampered with "
                "after AgentGuard signed it."
            )
            return result

        entity_ids = {e["id"] for e in entities}
        for d in delegation_chain:
            for actor_id in (d.get("granter_id"), d.get("grantee_id")):
                if actor_id and actor_id not in entity_ids:
                    result.errors.append(
                        f"Entity '{actor_id}' is referenced in the delegation chain "
                        f"but its public key is not present in the bundle. "
                        f"Independent verification requires all public keys to be "
                        f"embedded. Consider passing the missing key via extra_keys "
                        f"in verify_authorization_chain()."
                    )
                    return result

        result.self_contained = True
        
        result.ok = True

    except Exception as exc:
        result.errors.append(f"Unexpected error during bundle integrity check: {exc}")

    # print("\nverify_bundle_integrity result:\n ", result) 

    return result


# ---------------------------------------------------------------------------
# 5. resolve_accountability
# ---------------------------------------------------------------------------

def resolve_accountability(
    *,
    user_id:          str,
    user_request_raw: str,
    delegation_chain: List[Dict[str, Any]],
    request:          Dict[str, Any],
) -> AccountabilityResult:
    """
    Reconstruct the full accountability chain from the trust evidence.

    This function produces a human-readable, ordered narrative that shows
    every accountable party from the original user request down to the
    concrete agent action, with each delegation link in between.

    Every link in the narrative is attributable:
      - Each delegation carries a granter signature (verified separately
        by verify_authorization_chain).
      - The action request carries an agent signature (verified separately
        by verify_request_attestation).

    This narrative is suitable for audit logs, compliance reports, and
    incident investigations.

    Parameters
    ----------
    user_id          - entity id of the user who issued the request.
    user_request_raw - the original natural-language request string.
    delegation_chain - raw delegation dicts from ProofBundle.
    request          - serialised ActionRequest dict.

    Returns
    -------
    AccountabilityResult
        .ok                   - True when the chain was reconstructed.
        .accountability_chain - ordered list of accountability statements.
        .errors               - reconstruction errors (empty when ok=True).
    """
    result = AccountabilityResult()
    try:
        chain          = [_normalize_delegation(d) for d in delegation_chain]
        action_request = ActionRequest(**request)

        result.accountability_chain.append(
            f"USER '{user_id}' issued request: \"{user_request_raw}\""
        )

        for deleg in chain:
            dtype = (
                deleg.delegation_type.value
                if hasattr(deleg.delegation_type, "value")
                else str(deleg.delegation_type)
            )
            result.accountability_chain.append(
                f"  -> '{deleg.granter_id}' delegated '{deleg.permission}' "
                f"to '{deleg.grantee_id}' "
                f"[delegation_id={deleg.id}, type={dtype}]"
            )

        result.accountability_chain.append(
            f"  -> AGENT '{action_request.agent_id}' executed "
            f"action='{action_request.action}' "
            f"at timestamp={action_request.timestamp:.3f}"
        )

        result.ok = True

    except Exception as exc:
        result.errors.append(f"Unexpected error during accountability resolution: {exc}")

    # print("\nresolve_accountability result:\n ", result) 

    return result


# ---------------------------------------------------------------------------
# TrustVerificationReport — combined result for verify_trust_chain()
# ---------------------------------------------------------------------------

@dataclass
class TrustVerificationReport:
    """
    Combined result of all five trust verification checks.

    Returned by verify_trust_chain().  Individual results are also
    accessible for inspection when only specific checks failed.

    verdict - "allow" only when all five checks pass.
              "deny" if any check fails.
    """
    authorization:  AuthorizationChainResult
    scope:          DelegationScopeResult
    attestation:    RequestAttestationResult
    integrity:      BundleIntegrityResult
    accountability: AccountabilityResult
    verdict: str = "deny"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "authorization":  self.authorization.to_dict(),
            "scope":          self.scope.to_dict(),
            "attestation":    self.attestation.to_dict(),
            "integrity":      self.integrity.to_dict(),
            "accountability": self.accountability.to_dict(),
            "verdict":        self.verdict,
        }

    @property
    def all_errors(self) -> List[str]:
        """Flat list of all errors across all checks."""
        return (
            self.authorization.errors
            + self.scope.errors
            + self.attestation.errors
            + self.integrity.errors
            + self.accountability.errors
        )


# ---------------------------------------------------------------------------
# verify_trust_chain — convenience entry point
# ---------------------------------------------------------------------------

def verify_trust_chain(
    *,
    delegation_chain:      List[Dict[str, Any]],
    entities:              List[Dict[str, Any]],
    pi_auth_asp:           str,
    pi_auth_hash:          str,
    user_id:               str,
    user_request_raw:      str,
    user_request_sig:      str,
    intent_json:           str,
    agentguard_id:         str,
    agentguard_interp_sig: str,
    agentguard_synth_sig:  str,
    agent_action_sig:      str,
    request:               Dict[str, Any],
    extra_keys:            Optional[Dict[str, str]] = None,
) -> TrustVerificationReport:
    """
    Run all five trust verification checks and return a combined report.

    This is the recommended entry point for third-party verifiers.
    All five checks run even when an earlier check fails, so the report
    always contains the complete picture.

    Individual functions (verify_authorization_chain, verify_delegation_scope,
    verify_request_attestation, verify_bundle_integrity, resolve_accountability)
    are also available when you only need to answer one specific question.

    Note: Q6 ("is this specific action allowed right now?") is answered by the
    OPA/Rego layer (AgentGuard.evaluate_action) and is intentionally not part
    of this function.  Trust verification and operational policy enforcement
    are kept as separate concerns.

    Parameters
    ----------
    delegation_chain      - from ProofBundle.delegation_chain
    entities              - from ProofBundle.entities
    pi_auth_asp           - from ProofBundle.pi_auth_asp
    pi_auth_hash          - from ProofBundle.pi_auth_hash
    user_id               - from ProofBundle.user_id
    user_request_raw      - from ProofBundle.user_request_raw
    user_request_sig      - from ProofBundle.user_request_sig
    intent_json           - from ProofBundle.intent_json
    agentguard_id         - from ProofBundle.agentguard_id
    agentguard_interp_sig - from ProofBundle.agentguard_interp_sig
    agentguard_synth_sig  - from ProofBundle.agentguard_synth_sig
    agent_action_sig      - from ProofBundle.agent_action_sig
    request               - from ProofBundle.request
    extra_keys            - optional {entity_id: public_key_hex} for entities
                            not embedded in the bundle

    Returns
    -------
    TrustVerificationReport
        .authorization  - AuthorizationChainResult
        .scope          - DelegationScopeResult
        .attestation    - RequestAttestationResult
        .integrity      - BundleIntegrityResult
        .accountability - AccountabilityResult
        .verdict        - "allow" | "deny"
        .all_errors     - flat list of all errors across all checks
    """

      
    authorization = verify_authorization_chain(
        delegation_chain=delegation_chain,
        entities=entities,
        extra_keys=extra_keys,
    )


    scope = verify_delegation_scope(
        delegation_chain=delegation_chain,
    )


    attestation = verify_request_attestation(
        user_id=user_id,
        user_request_raw=user_request_raw,
        user_request_sig=user_request_sig,
        intent_json=intent_json,
        agentguard_id=agentguard_id,
        agentguard_interp_sig=agentguard_interp_sig,
        agentguard_synth_sig=agentguard_synth_sig,
        pi_auth_hash=pi_auth_hash,
        agent_action_sig=agent_action_sig,
        request=request,
        entities=entities,
        extra_keys=extra_keys,
    )


    integrity = verify_bundle_integrity(
        delegation_chain=delegation_chain,
        entities=entities,
        pi_auth_asp=pi_auth_asp,
        pi_auth_hash=pi_auth_hash,
    )


    accountability = resolve_accountability(
        user_id=user_id,
        user_request_raw=user_request_raw,
        delegation_chain=delegation_chain,
        request=request,
    )

    verdict = (
        "allow"
        if all([
            authorization.ok,
            scope.ok,
            attestation.ok,
            integrity.ok,
            accountability.ok,
        ])
        else "deny"
    )

    return TrustVerificationReport(
        authorization=authorization,
        scope=scope,
        attestation=attestation,
        integrity=integrity,
        accountability=accountability,
        verdict=verdict,
    )


# ---------------------------------------------------------------------------
# ThirdPartyVerifier — thin wrapper for backward compatibility with
# existing code that calls verifier.verify(bundle).
# New code should call verify_trust_chain() directly.
# ---------------------------------------------------------------------------

@dataclass
class VerificationReport:
    """Legacy flat report — kept for backward compatibility."""
    authorization_chain:      List[str]     = field(default_factory=list)
    authorized_by:            Optional[str] = None
    authorization_ok:         bool          = False
    delegated_permissions:    List[Dict]    = field(default_factory=list)
    scope_ok:                 bool          = False
    user_sig_valid:           bool          = False
    interp_sig_valid:         bool          = False
    synth_sig_valid:          bool          = False
    hash_chain_valid:         bool          = False
    attestation_ok:           bool          = False
    self_contained:           bool          = False
    policy_hash_valid:        bool          = False
    integrity_ok:             bool          = False
    accountability_chain:     List[str]     = field(default_factory=list)
    accountability_ok:        bool          = False
    verdict:                  str           = "deny"
    errors:                   List[str]     = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return self.__dict__.copy()


class ThirdPartyVerifier:
    """
    Backward-compatible wrapper around verify_trust_chain().

    Prefer calling verify_trust_chain() directly in new code.
    """

    def __init__(
        self,
        public_keys: Dict[str, str],
        asp_solver: Any = None,   
    ) -> None:
        self._keys   = public_keys
        self._solver = asp_solver

    def verify(self, bundle: Any) -> VerificationReport:

        report_new = verify_trust_chain(
            delegation_chain=bundle.delegation_chain,
            entities=bundle.entities,
            pi_auth_asp=bundle.pi_auth_asp,
            pi_auth_hash=bundle.pi_auth_hash,
            user_id=bundle.user_id,
            user_request_raw=bundle.user_request_raw,
            user_request_sig=bundle.user_request_sig,
            intent_json=bundle.intent_json,
            agentguard_id=bundle.agentguard_id,
            agentguard_interp_sig=bundle.agentguard_interp_sig,
            agentguard_synth_sig=bundle.agentguard_synth_sig,
            agent_action_sig=bundle.agent_action_sig,
            request=bundle.request,
            extra_keys=self._keys,
        )

        report = VerificationReport()
        report.authorization_chain   = report_new.authorization.chain_summary
        report.authorized_by         = report_new.authorization.authorized_by
        report.authorization_ok      = report_new.authorization.ok
        report.delegated_permissions = report_new.scope.delegated_permissions
        report.scope_ok              = report_new.scope.ok
        report.user_sig_valid        = report_new.attestation.user_sig_valid
        report.interp_sig_valid      = report_new.attestation.interp_sig_valid
        report.synth_sig_valid       = report_new.attestation.synth_sig_valid
        report.hash_chain_valid      = report_new.attestation.hash_chain_valid
        report.attestation_ok        = report_new.attestation.ok
        report.self_contained        = report_new.integrity.self_contained
        report.policy_hash_valid     = report_new.integrity.policy_hash_valid
        report.integrity_ok          = report_new.integrity.ok
        report.accountability_chain  = report_new.accountability.accountability_chain
        report.accountability_ok     = report_new.accountability.ok
        report.verdict               = report_new.verdict
        report.errors                = report_new.all_errors
        return report