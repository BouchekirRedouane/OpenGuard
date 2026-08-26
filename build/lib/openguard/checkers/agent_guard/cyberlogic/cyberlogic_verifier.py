"""
The verifier is split into two distinct phases:
  Phase 1 — Cryptographic pre-flight (Python): 
    C0   Sign_U( canonical(E) ) valid
    T4   Bundle freshness  (too old | future-dated)
    T5   Replay detection  (nonce already in seen_request_ids)
    C8   No duplicate delegation IDs  (cycle / replay guard)
    C2   Every granter's public key resolvable in entity map
    C3   Ed25519 signature on every delegation valid
    C4   Not revoked  (read from signed evidence index)
    T1   Not expired  (read from signed evidence index)
    T2   Not future-dated  (read from signed evidence index)
    T3   Monotonicity — created_at non-decreasing  (chain ordering guard)

  Phase 2 — Logical / semantic verification (clingo ASP)
    The solver receives a set of ground facts synthesized from the
    pre-flight validated data and evaluates the Cyberlogic rules.
    Any query that clingo cannot derive causes a BLOCKED verdict.

    C1   Root granter is AUTHORITY        (entity/2 + is_authority/1)
    C5   Non-leaf links are REDELEGABLE   (terminal_not_leaf/1 integrity constraint)
    C6   Chain connectivity               (chain_broken/3 derived fact)
    C7   Depth limit                      (chain_too_deep/1 derived fact)
    C9   Intermediate principals are AUTHORITY or ORCHESTRATOR
                                          (bad_intermediate/2 derived fact)
    AUTH authorized/2 + can_act/2         (the positive authorization proof)

The two phases are coupled: Phase 2 facts are only generated from data
that has already passed Phase 1.  This means ASP rules never see forged,
expired, revoked, or cryptographically invalid inputs.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set

from ..cyberlogic import crypto
from .cyberlogic_models import AttestedRequest, Delegation, Entity 
from ..engine.clingo_engine import ClingoEngine




# helpers
def _build_entity_map(entities: List[Entity]) -> Dict[str, Entity]:
    return {e.id: e for e in entities}

def _dtype_str(deleg: Delegation) -> str:
    v = deleg.delegation_type
    return v.value if hasattr(v, "value") else str(v)

def _exact_contains(child: str, parent: str) -> bool:
    return child == parent

def _asp_str(s: str) -> str:
    """Escape a Python string for use as an ASP string constant."""
    return s.replace("\\", "\\\\").replace('"', '\\"')


@dataclass
class AuthorizationBundleVerificationResult:
    ok:              bool             = False
    authorized_by:   Optional[Entity] = None
    chain_summary:   List[str]            = field(default_factory=list)
    delegations:     List[Dict[str, Any]] = field(default_factory=list)
    request_id:      Optional[str]   = None
    request_age_s:   Optional[float] = None
    replay_detected: bool            = False
    expired:         List[str] = field(default_factory=list)
    not_yet_valid:   List[str] = field(default_factory=list)
    non_monotonic:   List[str] = field(default_factory=list)
    asp_facts:       str        = ""
    asp_model:       List[str]  = field(default_factory=list)
    errors:          List[str] = field(default_factory=list)
    phase:           str        = "ok"   # "crypto" | "asp" | "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok":            self.ok,   # True only when every check in both phases passes. 
            "phase":         self.phase, # "crypto" | "asp" | "ok" — which phase caused a failure.
            "authorized_by": self.authorized_by.to_dict() if self.authorized_by else None,  # Root AUTHORITY Entity (populated on success).
            "request": {   
                "id":              self.request_id,   # Nonce from the bundle (used for replay detection).
                "age_seconds":     self.request_age_s,  #  Age of the bundle in seconds at verification time. 
                "replay_detected": self.replay_detected, # True if the nonce was already in seen_request_ids.
            },
            "chain_summary": self.chain_summary,  # Human-readable ordered delegation links. 
            "delegations":   self.delegations,
            "temporal": {
                "expired":       self.expired,   # Delegation IDs that failed T1.
                "not_yet_valid": self.not_yet_valid,  #  Delegation IDs that failed T2. 
                "non_monotonic": self.non_monotonic,  #  Delegation IDs that failed T3. 
            },
            "asp_facts": self.asp_facts, # The full ASP program fed to clingo 
            "asp_model":  self.asp_model, # The stable model returned by clingo 
            "errors":     self.errors, # Ordered list of failure reasons (empty when ok=True). 
        }


def _build_asp_facts(
    bundle:        AttestedRequest,
    max_depth:     int,
    _contains:     Callable[[str, str], bool],
) -> str:
    
    lines: List[str] = [
        "% === GROUND FACTS ===",
        "",
    ]

    # entity/2 facts
    for e in bundle.entities:
        etype = e.entity_type.value if hasattr(e.entity_type, "value") else str(e.entity_type)
        lines.append(f'entity("{_asp_str(e.public_key_hex)}","{_asp_str(e.id)}", {etype}).')

    lines.append("")

    # Group delegations by permission (preserving chain order via created_at)
    by_perm: Dict[str, List[Delegation]] = defaultdict(list)
    for d in bundle.delegation_chain:
        by_perm[d.permission].append(d)

    for perm, sub_chain in by_perm.items():
        sub_chain = sorted(sub_chain, key=lambda d: d.created_at or 0.0)
        perm_s = _asp_str(perm)
        n = len(sub_chain)

        lines.append(f"% --- permission: {perm} ---")
        lines.append(f'chain_length("{perm_s}", {n}).')

        for i, d in enumerate(sub_chain):
            did   = _asp_str(d.id)
            gtr   = _asp_str(d.granter_id)
            gte   = _asp_str(d.grantee_id)
            dtype = _dtype_str(d)

            lines.append(f'delegation("{did}", "{gtr}", "{gte}", "{perm_s}", {dtype}).')
            lines.append(f'chain_link("{did}", {i}, "{perm_s}").')

        

        # root_permission: the root authority's permission at chain head
        root = sub_chain[0]
        root_perm_s = _asp_str(root.permission)
        root_gtr_s  = _asp_str(root.granter_id)
        lines.append(f'root_permission("{root_gtr_s}", "{root_perm_s}").')

        # requested_permission: the leaf grantee is the one who acts
        leaf = sub_chain[-1]
        lines.append(f'requested_permission("{_asp_str(leaf.grantee_id)}", "{perm_s}").')

        lines.append("")

    # Policy knob
    lines.append(f"max_depth({max_depth}).")
    lines.append("")

    return "\n".join(lines)


def verify_authorization(
    attest_request_bundle:  AttestedRequest,
    seen_request_ids:       Optional[Set[str]]                   = None,
    max_depth:              int                                  = 10,
    max_age_seconds:        float                                = 300.0,
    max_clock_skew_seconds: float                                = 60.0,
    contains:               Optional[Callable[[str, str], bool]] = None,
    now:                    Optional[float]                      = None,
) -> AuthorizationBundleVerificationResult:
 
    result    = AuthorizationBundleVerificationResult()
    _now      = now if now is not None else time.time()
    _contains = contains if contains is not None else _exact_contains
    entity_map = _build_entity_map(attest_request_bundle.entities)

    # PHASE 1 — Cryptographic pre-flight
    try:
        
        # C0 — User signature over canonical evidence bundle E
        result.request_id = attest_request_bundle.request_id

        user_pub = getattr(attest_request_bundle.user_entity, "public_key_hex", None)
        if not user_pub:
            result.errors.append("C0: Missing user public key.")
            result.phase = "crypto"
            return result

        if not crypto.verify(
            public_key_hex=user_pub,
            message=attest_request_bundle.canonical_evidence_bytes(),
            signature_hex=attest_request_bundle.user_signed_req,
        ):
            result.errors.append("C0: Invalid user signature over evidence bundle E.")
            result.phase = "crypto"
            return result

        # T4 — Bundle freshness (too old | future-dated)
        age = _now - attest_request_bundle.issued_at
        result.request_age_s = age

        if age > max_age_seconds:
            result.errors.append(
                f"T4: Bundle too old ({age:.1f}s > {max_age_seconds}s)."
            )
            result.phase = "crypto"
            return result

        if age < -max_clock_skew_seconds:
            result.errors.append(
                f"T4: Bundle timestamp is in the future "
                f"(skew={-age:.1f}s > {max_clock_skew_seconds}s)."
            )
            result.phase = "crypto"
            return result

        # T5 — Replay detection
        if seen_request_ids is not None:
            if attest_request_bundle.request_id in seen_request_ids:
                result.replay_detected = True
                result.errors.append(
                    f"T5: Replay detected "
                    f"(request_id={attest_request_bundle.request_id!r})."
                )
                result.phase = "crypto"
                return result

        # Non-empty chain guard
        if not attest_request_bundle.delegation_chain:
            result.errors.append(
                "Empty delegation chain — nothing to verify."
            )
            result.phase = "crypto"
            return result

        # C8 — Global duplicate delegation ID  (cycle / replay guard)
        seen_ids: Set[str] = set()
        for d in attest_request_bundle.delegation_chain:
            if d.id in seen_ids:
                result.errors.append(
                    f"C8: Duplicate delegation id '{d.id}' — "
                    f"possible replay or cycle attack."
                )
                result.phase = "crypto"
                return result
            seen_ids.add(d.id)

        # Build evidence index from the *signed* evidence.
        # Temporal / revocation data is read from here so that post-sign
        # mutations are caught by C3 (signature mismatch) 

        evidence_index: Dict[str, Dict] = {
            stmt["id"]: stmt
            for stmt in attest_request_bundle.evidence
            if stmt.get("type") == "Delegation"
        }

        # Per-permission, per-link checks: T1, T2, T3, C2, C3, C4
        by_perm: Dict[str, List[Delegation]] = defaultdict(list)
        for d in attest_request_bundle.delegation_chain:
            by_perm[d.permission].append(d)

        authorized_roots: Dict[str, Entity] = {}

        for permission, sub_chain in by_perm.items():
            sub_chain = sorted(sub_chain, key=lambda d: d.created_at or 0.0)
            prev_created_at: Optional[float] = None

            for i, deleg in enumerate(sub_chain):
                is_leaf = i == len(sub_chain) - 1
                dtype   = _dtype_str(deleg)

                ev            = evidence_index.get(deleg.id, {})
                ev_created_at = ev.get("created_at", deleg.created_at)
                ev_expires_at = ev.get("expires_at",  deleg.expires_at)
                ev_revoked    = ev.get("revoked",     deleg.revoked)

                #  T1 — Expiry 
                if ev_expires_at is not None and _now > ev_expires_at:
                    result.expired.append(deleg.id)
                    result.errors.append(
                        f"T1: Delegation '{deleg.id}' expired at "
                        f"{ev_expires_at} (now={_now:.3f})."
                    )
                    result.phase = "crypto"
                    return result

                #  T2 — Future dating 
                if (
                    ev_created_at is not None
                    and ev_created_at > _now + max_clock_skew_seconds
                ):
                    result.not_yet_valid.append(deleg.id)
                    result.errors.append(
                        f"T2: Delegation '{deleg.id}' has a future created_at "
                        f"({ev_created_at:.3f} > now + skew)."
                    )
                    result.phase = "crypto"
                    return result

                #  T3 — Monotonicity 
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
                    result.phase = "crypto"
                    return result
                prev_created_at = ev_created_at

                # C2 — Public key resolvable ───────────────────────────
                granter_entity = entity_map.get(deleg.granter_id)
                if granter_entity is None:
                    result.errors.append(
                        f"C2: Granter entity '{deleg.granter_id}' not found "
                        f"(permission='{permission}', pos={i})."
                    )
                    result.phase = "crypto"
                    return result

                granter_pub = getattr(granter_entity, "public_key_hex", None)
                if not granter_pub:
                    result.errors.append(
                        f"C2: No public key for granter '{deleg.granter_id}' "
                        f"(pos={i})."
                    )
                    result.phase = "crypto"
                    return result

                # C3 — Ed25519 delegation signature valid 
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
                    result.phase = "crypto"
                    return result

                if not sig_valid:
                    result.errors.append(
                        f"C3: Invalid signature on delegation '{deleg.id}' "
                        f"({deleg.granter_id} -> {deleg.grantee_id})."
                    )
                    result.phase = "crypto"
                    return result

                #  C4 — Not revoked 
                if ev_revoked:
                    result.errors.append(
                        f"C4: Delegation '{deleg.id}' "
                        f"({deleg.granter_id} -> {deleg.grantee_id}) is revoked."
                    )
                    result.phase = "crypto"
                    return result

                # Accumulate chain summary 
                result.chain_summary.append(
                    f"{deleg.granter_id} -> {deleg.grantee_id} "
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

            authorized_roots[sub_chain[0].granter_id] = entity_map.get( # type: ignore
                sub_chain[0].granter_id
            )

        # Single root guard 
        if len(authorized_roots) != 1:
            result.errors.append(
                f"Multiple distinct root grantors: "
                f"{set(authorized_roots.keys())}. "
                f"Multi-authority bundles are not supported."
            )
            result.phase = "crypto"
            return result





        # PHASE 2 — ASP logical / semantic verification
        facts = _build_asp_facts(
            bundle=attest_request_bundle,
            max_depth=max_depth,
            _contains=_contains,
        )
        _ASP_RULES = _get_asp_initial_rules()
        full_program = facts + "\n" + _ASP_RULES
        result.asp_facts = full_program
        # print("full_program: \n", full_program, "\n")
        
        # TODO: TO be passed from the agentguard_core 
        clingoEngine = ClingoEngine() 
        solver_output = clingoEngine.solve_with_analysis(asp_program = full_program)
        result.asp_model = solver_output["model"]

        if not solver_output["satisfiable"]:
            result.errors.append(
                "ASP: Program is UNSATISFIABLE — integrity constraint violated. "
                "This is a critical policy error."
            )
            result.phase = "asp"
            return result

        # Translate violations into human-readable errors
        viols = solver_output["violations"]
        asp_error = False

        for perm, granter in viols["c1"]:
            result.errors.append(
                f"C1 (ASP): Root granter '{granter}' for permission '{perm}' "
                f"is not an AUTHORITY."
            )
            asp_error = True

        for did, perm in viols["c5"]:
            result.errors.append(
                f"C5 (ASP): Delegation '{did}' for '{perm}' is TERMINAL but "
                f"is not the leaf — re-delegation forbidden."
            )
            asp_error = True

        for perm, pos_a, pos_b in viols["c6"]:
            result.errors.append(
                f"C6 (ASP): Chain broken for '{perm}' between positions "
                f"{pos_a} and {pos_b} — grantee ≠ next granter."
            )
            asp_error = True

        for perm, length in viols["c7"]:
            result.errors.append(
                f"C7 (ASP): Sub-chain for '{perm}' has depth {length} > "
                f"max_depth={max_depth}. Delegation bombing?"
            )
            asp_error = True

        for did, granter, perm in viols["c9"]:
            result.errors.append(
                f"C9 (ASP): Intermediate granter '{granter}' in delegation "
                f"'{did}' for '{perm}' must be AUTHORITY or ORCHESTRATOR."
            )
            asp_error = True

        

        if asp_error:
            result.phase = "asp"
            return result

        # Check that every requested permission has bundle_ok/2 derived
        if solver_output["bundle_blocked"]:
            for agent, perm in solver_output["bundle_blocked"]:
                result.errors.append(
                    f"AUTH (ASP): Agent '{agent}' is NOT authorized for "
                    f"permission '{perm}' — bundle_ok/2 not derived."
                )
            result.phase = "asp"
            return result

        if not solver_output["bundle_ok"]:
            result.errors.append(
                "AUTH (ASP): No bundle_ok/2 atom derived — "
                "no permission was successfully authorized."
            )
            result.phase = "asp"
            return result

         # All checks passed — register nonce and return success
        result.authorized_by = next(
            v for v in authorized_roots.values() if v is not None
        )
        result.ok    = True
        result.phase = "ok"

        if seen_request_ids is not None:
            seen_request_ids.add(attest_request_bundle.request_id)

    except Exception as exc:
        result.errors.append(
            f"Unexpected error during bundle verification: {exc}"
        )
        result.phase = "crypto"

    return result


def _get_asp_initial_rules() -> str:
    return f"""
%======================================================================
% CYBERLOGIC AUTHORIZATION RULES — Phase 2 solver
%
% Checks encoded here (see module docstring for full list):
%   C1   root must be authority
%   C5   terminal delegation cannot be non-leaf
%   C6   chain connectivity
%   C7   depth limit
%   C9   intermediate principals must be authority or orchestrator
%   AUTH positive authorization proof
%======================================================================

%----------------------------------------------------------------------
% Entity classification
%----------------------------------------------------------------------
is_authority(E)    :- entity(_, E, authority).
is_orchestrator(E) :- entity(_, E, orchestrator).
is_actor(E)        :- entity(_, E, actor).
is_principal(E)    :- entity(_, E, _).

%----------------------------------------------------------------------
% C1 — Root of every sub-chain must be an AUTHORITY
%
% chain_link(DelegID, 0, Perm) identifies the root link (position 0).
% root_granter/2 extracts the granter at that position.
%----------------------------------------------------------------------
root_granter(Perm, Granter) :-
    chain_link(DelegID, 0, Perm),
    delegation(DelegID, Granter, _, Perm, _).

c1_violation(Perm, Granter) :-
    root_granter(Perm, Granter),
    not is_authority(Granter).

%----------------------------------------------------------------------
% C5 — TERMINAL delegation must only appear as the leaf link
%
% The leaf position for permission Perm is (Len - 1).
% Any terminal delegation at position < Len-1 is a C5 violation.
%----------------------------------------------------------------------
c5_violation(DelegID, Perm) :-
    chain_link(DelegID, Pos, Perm),
    chain_length(Perm, Len),
    Pos < Len - 1,
    delegation(DelegID, _, _, Perm, terminal).

%----------------------------------------------------------------------
% C6 — Chain connectivity
%
% For each consecutive pair (i, i+1) in a sub-chain:
%   grantee of link[i] == granter of link[i+1]
%----------------------------------------------------------------------
c6_violation(Perm, PosA, PosB) :-
    chain_link(DA, PosA, Perm),
    PosB = PosA + 1,
    chain_link(DB, PosB, Perm),
    delegation(DA, _, GranteeA, Perm, _),
    delegation(DB, GranterB, _, Perm, _),
    GranteeA != GranterB.

%----------------------------------------------------------------------
% C7 — Depth limit
%
% max_depth/1 is supplied as a ground fact by the Python layer.
%----------------------------------------------------------------------
c7_violation(Perm, Len) :-
    chain_length(Perm, Len),
    max_depth(MaxD),
    Len > MaxD.

%----------------------------------------------------------------------
% C9 — Intermediate principals must be AUTHORITY or ORCHESTRATOR
%
% An intermediate link is one that is neither the root (pos=0)
% nor the leaf (pos=Len-1).
%----------------------------------------------------------------------
c9_violation(DelegID, Granter, Perm) :-
    chain_link(DelegID, Pos, Perm),
    chain_length(Perm, Len),
    Pos > 0,
    Pos < Len - 1,
    delegation(DelegID, Granter, _, Perm, _),
    not is_authority(Granter),
    not is_orchestrator(Granter).


%----------------------------------------------------------------------
% Transitive control (Cyberlogic "controls" predicate)
%
% An authority controls every permission in root_permission/2.
% A redelegable grant propagates control downward.
%----------------------------------------------------------------------
controls(Authority, Perm) :-
    is_authority(Authority),
    root_permission(Authority, Perm).

controls(Grantee, Perm) :-
    delegation(DelegID, Granter, Grantee, Perm, redelegable),
    controls(Granter, Perm).

%----------------------------------------------------------------------
% Delegation validity (requires granter to control permission)
%----------------------------------------------------------------------
delegation_valid(Granter, Grantee, Perm, DelegID) :-
    delegation(DelegID, Granter, Grantee, Perm, terminal),
    controls(Granter, Perm).

delegation_valid(Granter, Grantee, Perm, DelegID) :-
    delegation(DelegID, Granter, Grantee, Perm, redelegable),
    controls(Granter, Perm).

%----------------------------------------------------------------------
% Authorization  (positive proof — AUTH)
%----------------------------------------------------------------------
authorized(Grantee, Perm) :-
    delegation_valid(_, Grantee, Perm, _),
    is_principal(Grantee).

can_act(Agent, Perm) :-
    authorized(Agent, Perm).

%----------------------------------------------------------------------
% Aggregate violation flag — any violation blocks authorization
%----------------------------------------------------------------------
any_violation :-
    c1_violation(_, _).
any_violation :-
    c5_violation(_, _).
any_violation :-
    c6_violation(_, _, _).
any_violation :-
    c7_violation(_, _).
any_violation :-
    c9_violation(_, _, _).

%----------------------------------------------------------------------
% Top-level verdict
%
% bundle_ok(Agent, Perm) holds iff:
%   • no structural violation detected
%   • the agent can act on every requested permission
%----------------------------------------------------------------------
bundle_ok(Agent, Perm) :-
    requested_permission(Agent, Perm),
    can_act(Agent, Perm),
    not any_violation.

bundle_blocked(Agent, Perm) :-
    requested_permission(Agent, Perm),
    not bundle_ok(Agent, Perm).    
"""