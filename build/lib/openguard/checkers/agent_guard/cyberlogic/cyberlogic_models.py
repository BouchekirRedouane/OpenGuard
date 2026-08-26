from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def new_id(prefix: str = "") -> str:
    """Generate a fresh unique identifier."""
    uid = str(uuid.uuid4()).replace("-", "")
    return f"{prefix}{uid}" if prefix else uid



# Enumerations
class EntityType(str, Enum):
    AUTHORITY = "authority"
    ORCHESTRATOR    = "orchestrator"
    ACTOR = "actor"

class DelegationType(str, Enum):
    """
    terminal    Grantee may act but NOT re-delegate (leaf delegation).
    redelegable Grantee gains 'controls' and may further delegate.
    """
    TERMINAL    = "terminal"
    REDELEGABLE = "redelegable"


class OutcomeType(str, Enum):
    SUCCESS = "success"
    DENIED  = "denied"
    ERROR   = "error"


# Principals (Entity: A cryptographic principal) 
@dataclass
class Entity:
    id: str
    name: str
    entity_type: EntityType
    public_key_hex: str
    created_at: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
 
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id":             self.id,
            "name":           self.name,
            "entity_type":    self.entity_type.value,
            "public_key_hex": self.public_key_hex,
            "created_at":     self.created_at,
            "metadata":       self.metadata,
        }
 
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Entity":
        return cls(
            id=d["id"],
            name=d["name"],
            entity_type=EntityType(d["entity_type"]),
            public_key_hex=d["public_key_hex"],
            created_at=d.get("created_at", 0.0),
            metadata=d.get("metadata", {}),
        )


# ── Delegation ────────────────────────────────────────────────────────────────
 
@dataclass
class Delegation:
    id: str
    granter_id: str
    grantee_id: str
    permission: str
    delegation_type: DelegationType
    granter_signature: str
    created_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    revoked: bool = False
    revocation_sig: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
 
    def canonical_bytes(self) -> bytes:
        payload = {
            "id":              self.id,
            "granter_id":      self.granter_id,
            "grantee_id":      self.grantee_id,
            "permission":      self.permission,
            "delegation_type": self.delegation_type.value,
            "created_at":      self.created_at,
            "expires_at":      self.expires_at,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
 
    def revocation_canonical_bytes(self) -> bytes:
        payload = {
            "delegation_id": self.id,
            "revoked_by":    self.granter_id,
            "revoked_at":    time.time(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
 
    def to_logic(self) -> Dict[str, Any]:
        """
        Emit the Cyberlogic logical statement for this delegation.
 
        REDELEGABLE  ->  granter says (grantee controls permission)
                        P₁ ▷ canDelegate(P₂, φ)
        TERMINAL     ->  granter says (grantee may_act permission)
                        P₁ ▷ mayAct(P₂, φ)
        """
        predicate = (
            "controls"
            if self.delegation_type == DelegationType.REDELEGABLE
            else "may_act"
        )
        return {
            "type":       "Delegation",
            "id":         self.id,
            "authority":  self.granter_id,
            "predicate":  predicate,
            "subject":    self.grantee_id,
            "permission": self.permission,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "revoked":    self.revoked,
        }
 
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id":                self.id,
            "granter_id":        self.granter_id,
            "grantee_id":        self.grantee_id,
            "permission":        self.permission,
            "delegation_type":   self.delegation_type.value,
            "granter_signature": self.granter_signature,
            "created_at":        self.created_at,
            "expires_at":        self.expires_at,
            "revoked":           self.revoked,
            "revocation_sig":    self.revocation_sig,
            "metadata":          self.metadata,
        }
 
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Delegation":
        return cls(
            id=d["id"],
            granter_id=d["granter_id"],
            grantee_id=d["grantee_id"],
            permission=d["permission"],
            delegation_type=DelegationType(d["delegation_type"]),
            granter_signature=d["granter_signature"],
            created_at=d.get("created_at", 0.0),
            expires_at=d.get("expires_at"),
            revoked=d.get("revoked", False),
            revocation_sig=d.get("revocation_sig"),
            metadata=d.get("metadata", {}),
        )
 
 
# ── AttestedRequest  (self-contained bundle K) ───────────────────────────────
 
@dataclass
class AttestedRequest:
    """
    Self-contained evidence bundle  K = ( E, chain, entities ).
 
    Paper mapping
    -------------
    claim            φ  — structured claim (nonce, user_id, content, timestamp)
    evidence         E  = { U says φ } ∪ D  — logical statements signed by U
    user_signed_req  Sign_U( canonical(E) )  — K ⊢ φ in Cyberlogic
    delegation_chain typed Delegation objects for C2 / C3 (crypto checks)
    entities         typed Entity objects carrying public keys
 
    The bundle is self-contained: verify_bundle() requires no additional
    parameters beyond the bundle itself, the replay cache, and policy knobs.
    """
    request_id:       str
    user_entity:      Entity                  # U — the root AUTHORITY
    user_request_raw: str                     # q  — natural language
    claim:            Dict[str, Any]          # φ
    evidence:         List[Dict[str, Any]]    # E = { U says φ } ∪ D
    user_signed_req:  str                     # Sign_U( canonical(E) )
    delegation_chain: List[Delegation]        # typed objects for crypto
    entities:         List[Entity]            # public-key registry
    issued_at:        float = field(default_factory=time.time)
 
    # ------------------------------------------------------------------
    # canonical_evidence_bytes — single source of truth for signing
    # ------------------------------------------------------------------
    def canonical_evidence_bytes(self) -> bytes:
        """
        Deterministic serialisation of E.
        Called by both attest_request() (signer) and verify_bundle() (verifier).
        """
        return json.dumps(
            self.evidence, sort_keys=True, separators=(",", ":")
        ).encode()
 
    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id":       self.request_id,
            "user_entity":      self.user_entity.to_dict(),
            "user_request_raw": self.user_request_raw,
            "claim":            self.claim,
            "evidence":         self.evidence,
            "user_signed_req":  self.user_signed_req,
            "delegation_chain": [d.to_dict() for d in self.delegation_chain],
            "entities":         [e.to_dict() for e in self.entities],
            "issued_at":        self.issued_at,
        }
 
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)
 
    @classmethod
    def from_json(cls, raw: str) -> "AttestedRequest":
        data = json.loads(raw)
        return cls(
            request_id=data["request_id"],
            user_entity=Entity.from_dict(data["user_entity"]),
            user_request_raw=data["user_request_raw"],
            claim=data["claim"],
            evidence=data["evidence"],
            user_signed_req=data["user_signed_req"],
            delegation_chain=[Delegation.from_dict(d) for d in data["delegation_chain"]],
            entities=[Entity.from_dict(e) for e in data["entities"]],
            issued_at=data["issued_at"],
        )
 
# Proofs: An assertion that *agent_id* is authorized for *permission*.
@dataclass
class Proof:
    """
    An assertion that *agent_id* is authorized for *permission*.

    The Python layer constructs this from the delegation chain; the ASP
    solver is asked to confirm it via the proof_valid/3 predicate.

    delegation_chain  ordered list of Delegation.id values from root -> agent
    """
    id: str
    agent_id: str
    permission: str
    delegation_chain: List[str]  # delegation IDs, root -> leaf order
    created_at: float = field(default_factory=time.time)

    def to_asp_fact(self) -> str:
        return f'proof("{self.id}", "{self.agent_id}", "{self.permission}").'

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "permission": self.permission,
            "delegation_chain": self.delegation_chain,
            "created_at": self.created_at,
        }





# Action Requests
@dataclass
class ActionRequest:
    """
    A signed request by an agent to perform an *action* under a claimed
    *permission_claimed*, backed by a *proof_id*.

    The agent signs the canonical form of this record to prove intent.
    """
    id: str
    agent_id: str
    action: str
    permission_claimed: str
    payload: Dict[str, Any]
    proof_id: str
    agent_signature: str   # Ed25519 over canonical_bytes()
    timestamp: float = field(default_factory=time.time)

    def canonical_bytes(self) -> bytes:
        payload = {
            "id": self.id,
            "agent_id": self.agent_id,
            "action": self.action,
            "permission_claimed": self.permission_claimed,
            "payload": self.payload,
            "proof_id": self.proof_id,
            "timestamp": self.timestamp,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "agent_id": self.agent_id,
            "action": self.action,
            "permission_claimed": self.permission_claimed,
            "payload": self.payload,
            "proof_id": self.proof_id,
            "agent_signature": self.agent_signature,
            "timestamp": self.timestamp,
        }


# Action Results
@dataclass
class ActionResult:
    """Result returned by the system after evaluating an ActionRequest."""
    request_id: str
    outcome: OutcomeType
    message: str
    proof_valid: bool
    chain_explanation: List[str]   # Human-readable delegation chain
    timestamp: float = field(default_factory=time.time)
    asp_model_facts: List[str] = field(default_factory=list)  # Solver output

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "outcome": self.outcome.value,
            "message": self.message,
            "proof_valid": self.proof_valid,
            "chain_explanation": self.chain_explanation,
            "timestamp": self.timestamp,
            "asp_model_facts": self.asp_model_facts,
        }


# Audit Entries

@dataclass
class AuditEntry:
    """
    Immutable audit log record.

    signatures  map of entity_id -> hex signature so any principal who
                  was involved can countersign (non-repudiation).
    """
    id: str
    entry_type: str      # "action_attempt" | "delegation" | "revocation" | "agent_created"
    timestamp: float
    actor_id: str
    details: Dict[str, Any]
    outcome: OutcomeType
    signatures: Dict[str, str]  # entity_id -> hex-encoded signature

    def canonical_bytes(self) -> bytes:
        """Deterministic representation for signature verification."""
        payload = {
            "id": self.id,
            "entry_type": self.entry_type,
            "timestamp": self.timestamp,
            "actor_id": self.actor_id,
            "details": self.details,
            "outcome": self.outcome.value,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "entry_type": self.entry_type,
            "timestamp": self.timestamp,
            "actor_id": self.actor_id,
            "details": self.details,
            "outcome": self.outcome.value,
            "signatures": self.signatures,
        }

