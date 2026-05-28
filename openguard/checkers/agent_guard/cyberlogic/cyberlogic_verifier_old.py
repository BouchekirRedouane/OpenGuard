"""
verifier.py  — verify_bundle (updated)
========================================
Single entry point aligned with the paper's bundle verification protocol.

    verify_bundle(K, …)  →  BundleVerificationResult

K = AttestedRequest is self-contained: it carries E (logical evidence),
delegation_chain (typed Delegation objects for crypto), and entities
(public-key registry). No extra parameters are required beyond K itself
and the policy knobs (replay cache, depth limit, time windows).

Name rationale
--------------
The paper refers to this operation as "bundle verification" — the PDP
evaluates the proof bundle π to confirm K ⊢ φ holds. The previous name
verify_user_request was implementation-level; verify_bundle names the
*protocol step* from the paper.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ..cyberlogic import crypto
from .cyberlogic_models import AttestedRequest, Delegation, DelegationType, Entity, EntityType


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_entity_map(entities: List[Entity]) -> Dict[str, Entity]:
    return {e.id: e for e in entities}


def _dtype_str(deleg: Delegation) -> str:
    return (
        deleg.delegation_type.value
        if hasattr(deleg.delegation_type, "value")
        else str(deleg.delegation_type)
    )


def _is_redelegable(deleg: Delegation) -> bool:
    dtype = deleg.delegation_type
    if isinstance(dtype, DelegationType):
        return dtype == DelegationType.REDELEGABLE
    return str(dtype).lower() == DelegationType.REDELEGABLE.value


def _exact_contains(child: str, parent: str) -> bool:
    return child == parent


# ── Result ────────────────────────────────────────────────────────────────────

@dataclass
class BundleVerificationResult:
    """
    Result of verify_bundle().

    ok               True only when every check passes.
    authorized_by    Root AUTHORITY Entity (set on success).
    chain_summary    Human-readable ordered delegation links.
    delegations      Structured inventory of every verified link.
    request_id       Nonce from the bundle (used for replay detection).
    request_age_s    Age of the bundle in seconds at verification time.
    replay_detected  True if the nonce was already in seen_request_ids.
    expired          Delegation IDs that failed T1.
    not_yet_valid    Delegation IDs that failed T2.
    non_monotonic    Delegation IDs that failed T3.
    errors           Ordered list of failure reasons (empty when ok=True).
    """
    ok:              bool            = False
    authorized_by:   Optional[Entity] = None

    chain_summary:   List[str]            = field(default_factory=list)
    delegations:     List[Dict[str, Any]] = field(default_factory=list)

    request_id:      Optional[str]   = None
    request_age_s:   Optional[float] = None
    replay_detected: bool            = False

    expired:         List[str] = field(default_factory=list)
    not_yet_valid:   List[str] = field(default_factory=list)
    non_monotonic:   List[str] = field(default_factory=list)

    errors:          List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "authorized_by": (
                self.authorized_by.to_dict()
                if self.authorized_by is not None else None
            ),
            "request": {
                "id":              self.request_id,
                "age_seconds":     self.request_age_s,
                "replay_detected": self.replay_detected,
            },
            "chain_summary": self.chain_summary,
            "delegations":   self.delegations,
            "temporal": {
                "expired":       self.expired,
                "not_yet_valid": self.not_yet_valid,
                "non_monotonic": self.non_monotonic,
            },
            "errors": self.errors,
        }


# ── Main verifier ─────────────────────────────────────────────────────────────

def verify_authorization(
    attest_request_bundle: AttestedRequest,
    seen_request_ids:       Optional[set]                        = None,
    max_depth:              int                                  = 10,
    max_age_seconds:        float                                = 300.0,
    max_clock_skew_seconds: float                                = 60.0,
    contains:               Optional[Callable[[str, str], bool]] = None,
    now:                    Optional[float]                      = None,
) -> BundleVerificationResult:
    """
    Verify a self-contained AttestedRequest bundle.

    Implements the bundle verification protocol from the paper:
    confirms that K ⊢ φ holds — i.e. the evidence bundle K cryptographically
    establishes the claim φ and the full delegation chain.

    All checks halt on the first failure; no partial authorization is granted.
    On success, the request nonce is registered in seen_request_ids.

    Parameters
    ----------
    bundle                  Self-contained AttestedRequest K.
    seen_request_ids        Mutable nonce cache for replay detection (T5).
                            Pass None to skip (stateless / offline use).
    max_depth               Maximum delegation chain depth per permission.
    max_age_seconds         Maximum bundle age in seconds.
    max_clock_skew_seconds  Tolerance for future-dated timestamps.
    contains                Permission containment predicate
                            (child, parent) → bool.
                            Defaults to exact equality.
    now                     Injectable verification timestamp (for testing).

    Checks
    ------
    C0   Sign_U( canonical(E) ) valid
    T4   Bundle freshness
    T5   Replay detection
    C8   No duplicate delegation IDs
    C1   Root granter is AUTHORITY
    T1   Delegation not expired
    T2   Delegation not future-dated
    T3   created_at non-decreasing along sub-chain
    C2   Granter public key resolvable
    C3   Ed25519 delegation signature valid
    C4   Delegation not revoked
    C5   Non-leaf links are REDELEGABLE
    C6   Chain connectivity: grantee[i] == granter[i+1]
    C9   Intermediate granters are AUTHORITY or ORCHESTRATOR
    C10  Permission scope: child ⊆ parent  (DL[K→L]φ)
    """
    result     = BundleVerificationResult()
    _now       = now if now is not None else time.time()
    _contains  = contains if contains is not None else _exact_contains
    entity_map = _build_entity_map(attest_request_bundle.entities)

    try:

        # =================================================================
        # C0 — Sign_U( canonical(E) )
        #
        # canonical_evidence_bytes() is shared with attest_request() —
        # signer and verifier are guaranteed to operate on identical bytes.
        # =================================================================
        result.request_id = attest_request_bundle.request_id

        user_pub = getattr(attest_request_bundle.user_entity, "public_key_hex", None)
        if not user_pub:
            result.errors.append("C0: Missing user public key.")
            return result

        if not crypto.verify(
            public_key_hex=user_pub,
            message=attest_request_bundle.canonical_evidence_bytes(),
            signature_hex=attest_request_bundle.user_signed_req,
        ):
            result.errors.append("C0: Invalid user signature over evidence bundle E.")
            return result

        # =================================================================
        # T4 — Bundle freshness
        # =================================================================
        age = _now - attest_request_bundle.issued_at
        result.request_age_s = age

        if age > max_age_seconds:
            result.errors.append(
                f"T4: Bundle too old ({age:.1f}s > {max_age_seconds}s)."
            )
            return result

        if age < -max_clock_skew_seconds:
            result.errors.append(
                f"T4: Bundle timestamp is in the future "
                f"(skew={-age:.1f}s > {max_clock_skew_seconds}s)."
            )
            return result

        # =================================================================
        # T5 — Replay detection
        # =================================================================
        if seen_request_ids is not None:
            if attest_request_bundle.request_id in seen_request_ids:
                result.replay_detected = True
                result.errors.append(
                    f"T5: Replay detected (request_id={attest_request_bundle.request_id!r})."
                )
                return result

        # =================================================================
        # Non-empty chain
        # =================================================================
        if not attest_request_bundle.delegation_chain:
            result.errors.append("Empty delegation chain — nothing to verify.")
            return result

        # =================================================================
        # C8 — Global duplicate delegation ID  (replay / cycle guard)
        # Runs before grouping: catches duplicates across permissions too.
        # =================================================================
        seen_ids: set = set()
        for d in attest_request_bundle.delegation_chain:
            if d.id in seen_ids:
                result.errors.append(
                    f"C8: Duplicate delegation id '{d.id}' — "
                    f"possible replay or cycle attack."
                )
                return result
            seen_ids.add(d.id)

        # =================================================================
        # Build evidence index — temporal checks read from the *signed*
        # evidence so that field mutations after signing are caught by C3
        # (signature mismatch) rather than silently accepted here.
        # =================================================================
        evidence_index: Dict[str, Dict] = {
            stmt["id"]: stmt
            for stmt in attest_request_bundle.evidence
            if stmt.get("type") == "Delegation"
        }

        # =================================================================
        # Group by permission — each permission has its own sub-chain
        # =================================================================
        by_permission: Dict[str, List[Delegation]] = defaultdict(list)
        for d in attest_request_bundle.delegation_chain:
            by_permission[d.permission].append(d)

        authorized_roots: Dict[str, Entity] = {}

        for permission, sub_chain in by_permission.items():

            sub_chain = sorted(sub_chain, key=lambda d: d.created_at or 0.0)

            # =============================================================
            # C7 — Depth limit
            # =============================================================
            if len(sub_chain) > max_depth:
                result.errors.append(
                    f"C7: Sub-chain for '{permission}' exceeds max depth "
                    f"{max_depth} (actual={len(sub_chain)}). Delegation bombing?"
                )
                return result

            # =============================================================
            # C1 — Root granter must be AUTHORITY
            # =============================================================
            root_entity = entity_map.get(sub_chain[0].granter_id)
            if root_entity is None:
                result.errors.append(
                    f"C1: Root granter '{sub_chain[0].granter_id}' for "
                    f"permission '{permission}' is not in the entity list."
                )
                return result

            if root_entity.entity_type != EntityType.AUTHORITY:
                result.errors.append(
                    f"C1: Root granter '{sub_chain[0].granter_id}' for "
                    f"permission '{permission}' is not an AUTHORITY "
                    f"(role='{root_entity.entity_type.value}')."
                )
                return result

            prev_created_at: Optional[float] = None

            for i, deleg in enumerate(sub_chain):
                is_leaf     = i == len(sub_chain) - 1
                is_root_lnk = i == 0
                dtype       = _dtype_str(deleg)

                # Read temporal fields from signed evidence (not the mutable
                # Delegation object) — mutation after signing → C3 fails.
                ev            = evidence_index.get(deleg.id, {})
                ev_created_at = ev.get("created_at", deleg.created_at)
                ev_expires_at = ev.get("expires_at", deleg.expires_at)
                ev_revoked    = ev.get("revoked",    deleg.revoked)

                # =========================================================
                # T1 — Expiry
                # =========================================================
                if ev_expires_at is not None and _now > ev_expires_at:
                    result.expired.append(deleg.id)
                    result.errors.append(
                        f"T1: Delegation '{deleg.id}' expired at "
                        f"{ev_expires_at} (now={_now:.3f})."
                    )
                    return result

                # =========================================================
                # T2 — Future dating
                # =========================================================
                if (
                    ev_created_at is not None
                    and ev_created_at > _now + max_clock_skew_seconds
                ):
                    result.not_yet_valid.append(deleg.id)
                    result.errors.append(
                        f"T2: Delegation '{deleg.id}' has a future created_at "
                        f"({ev_created_at:.3f} > now={_now:.3f} + skew)."
                    )
                    return result

                # =========================================================
                # T3 — Monotonicity
                # =========================================================
                if (
                    prev_created_at is not None
                    and ev_created_at is not None
                    and ev_created_at < prev_created_at
                ):
                    result.non_monotonic.append(deleg.id)
                    result.errors.append(
                        f"T3: Delegation '{deleg.id}' has created_at "
                        f"({ev_created_at:.3f}) before its predecessor "
                        f"({prev_created_at:.3f}) — non-monotonic chain."
                    )
                    return result
                prev_created_at = ev_created_at

                # =========================================================
                # C2 — Public key resolvable
                # =========================================================
                granter_entity = entity_map.get(deleg.granter_id)
                if granter_entity is None:
                    result.errors.append(
                        f"C2: Granter entity '{deleg.granter_id}' not found "
                        f"(permission='{permission}', position={i})."
                    )
                    return result

                granter_pub = getattr(granter_entity, "public_key_hex", None)
                if not granter_pub:
                    result.errors.append(
                        f"C2: No public key for granter '{deleg.granter_id}' "
                        f"(position={i})."
                    )
                    return result

                # =========================================================
                # C3 — Delegation signature valid  [K ⊢ φ in Cyberlogic]
                # =========================================================
                try:
                    sig_valid = crypto.verify(
                        public_key_hex=granter_pub,
                        message=deleg.canonical_bytes(),
                        signature_hex=deleg.granter_signature,
                    )
                except Exception as exc:
                    result.errors.append(
                        f"C3: Signature check error on '{deleg.id}': {exc}"
                    )
                    return result

                if not sig_valid:
                    result.errors.append(
                        f"C3: Invalid signature on delegation '{deleg.id}' "
                        f"({deleg.granter_id} → {deleg.grantee_id})."
                    )
                    return result

                # =========================================================
                # C4 — Not revoked (from signed evidence)
                # =========================================================
                if ev_revoked:
                    result.errors.append(
                        f"C4: Delegation '{deleg.id}' "
                        f"({deleg.granter_id} → {deleg.grantee_id}) is revoked."
                    )
                    return result

                # =========================================================
                # C5 — Non-leaf links must be REDELEGABLE
                # =========================================================
                if not is_leaf and not _is_redelegable(deleg):
                    result.errors.append(
                        f"C5: Delegation '{deleg.id}' for '{permission}' is "
                        f"TERMINAL but is not the leaf — re-delegation forbidden."
                    )
                    return result

                # =========================================================
                # C6 — Chain connectivity  (Says-calculus path)
                # =========================================================
                if not is_leaf:
                    nxt = sub_chain[i + 1]
                    if deleg.grantee_id != nxt.granter_id:
                        result.errors.append(
                            f"C6: Chain broken at position {i} for "
                            f"'{permission}': grantee '{deleg.grantee_id}' of "
                            f"'{deleg.id}' ≠ granter '{nxt.granter_id}' of "
                            f"'{nxt.id}'."
                        )
                        return result

                # =========================================================
                # C9 — Intermediate principal roles
                # ACTORs hold no 'controls' predicate — cannot re-delegate.
                # =========================================================
                if not is_root_lnk and not is_leaf:
                    allowed = {EntityType.AUTHORITY, EntityType.ORCHESTRATOR}
                    if granter_entity.entity_type not in allowed:
                        result.errors.append(
                            f"C9: Intermediate granter '{deleg.granter_id}' "
                            f"at position {i} has role "
                            f"'{granter_entity.entity_type.value}'. Only "
                            f"AUTHORITY or ORCHESTRATOR may issue redelegable "
                            f"grants — ACTORs hold no 'controls' predicate."
                        )
                        return result

                # =========================================================
                # C10 — Permission scope containment  [DL[K→L]φ]
                # =========================================================
                if i > 0:
                    parent_perm = sub_chain[i - 1].permission
                    if not _contains(deleg.permission, parent_perm):
                        result.errors.append(
                            f"C10: Permission scope violation at position {i} "
                            f"for '{permission}': '{deleg.permission}' is not "
                            f"contained in '{parent_perm}'. "
                            f"DL[K→L]φ forbids scope widening."
                        )
                        return result

                # Accumulate verified link
                result.chain_summary.append(
                    f"{deleg.granter_id} → {deleg.grantee_id} "
                    f"[perm='{permission}', type={dtype}, "
                    f"sig={deleg.granter_signature[:16]}...]"
                )
                result.delegations.append({
                    "position":   i,
                    "granter":    deleg.granter_id,
                    "grantee":    deleg.grantee_id,
                    "permission": deleg.permission,
                    "type":       dtype,
                    "expires_at": ev_expires_at,
                })

            authorized_roots[sub_chain[0].granter_id] = root_entity

        # =================================================================
        # Single root authority across all permission sub-chains
        # =================================================================
        if len(authorized_roots) != 1:
            result.errors.append(
                f"Multiple distinct root authorities: "
                f"{set(authorized_roots.keys())}. "
                f"Multi-authority bundles are not supported."
            )
            return result

        # =================================================================
        # All checks passed — register nonce only now to allow legitimate
        # retries after a failed verification without burning the nonce.
        # =================================================================
        result.authorized_by = next(iter(authorized_roots.values()))
        result.ok = True

        if seen_request_ids is not None:
            seen_request_ids.add(attest_request_bundle.request_id)

    except Exception as exc:
        result.errors.append(f"Unexpected error during bundle verification: {exc}")

    return result