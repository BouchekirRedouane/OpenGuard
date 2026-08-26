from __future__ import annotations

from typing import Callable, Optional
from ..utils import OpenGuardLogger

from . import crypto
from .cyberlogic_models import (
    Delegation,
    DelegationType,
    Entity,
    EntityType,
    Proof,
    new_id,
)


_MODULE_TAG = {"module_tag": "AGENTGUARD-Principal"} 
logger = OpenGuardLogger.get_logger()

class Principal:
    """
    Abstract base for all principals 

    Stores the Entity metadata and a *signing callable*; provides:
      * sign(message)  — produce a hex signature
      * verify_signature(pub_hex, message, sig)  — verify a signature
      * fingerprint    — short key fingerprint for display
    """

    def __init__(self, entity: Entity, secret_key_hex: str) -> None:
        self.entity = entity
        self._signer: Callable[[bytes], str] = (
            lambda msg, _k=secret_key_hex: crypto.sign(_k, msg)
        )
        del secret_key_hex  # explicit removal from the local frame

    @property
    def id(self) -> str:
        return self.entity.id

    @property
    def name(self) -> str:
        return self.entity.name

    @property
    def public_key_hex(self) -> str:
        return self.entity.public_key_hex

    @property
    def fingerprint(self) -> str:
        return crypto.fingerprint(self.public_key_hex)

    # Cryptographic operations
    def sign(self, message: bytes) -> str:
        """Sign *message* using the pre-built signer closure."""
        return self._signer(message)

    def verify_signature(self, public_key_hex: str, message: bytes, signature_hex: str) -> bool:
        """Verify a signature using any public key."""
        return crypto.verify(public_key_hex, message, signature_hex)

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.id!r} fp={self.fingerprint} name={self.name} public_key_hex={self.public_key_hex} type={self.entity.entity_type} created_at={self.entity.created_at} metadata={self.entity.metadata} >"


# Authority
class Authority(Principal):
    """
    A root trust anchor in the system.

    Authorities can:
      * Control root permissions (declared in the system configuration).
      * Issue delegations to Orchestrators or Actors.
      * Revoke any delegation they issued.
    """

    def __init__(self, entity: Entity, secret_key_hex: str) -> None:
        assert entity.entity_type == EntityType.AUTHORITY, \
            f"Entity {entity.id} is not an authority"
        super().__init__(entity, secret_key_hex)

    # ------------------------------------------------------------------
    # Delegation issuance
    # ------------------------------------------------------------------

    def delegate(
        self,
        grantee: Entity,
        permission: str,
        delegation_type: DelegationType = DelegationType.TERMINAL,
        expires_at: Optional[float] = None,
        metadata: Optional[dict] = None,
    ) -> Delegation:
        """
        Issue a signed delegation granting *grantee* the *permission*.

        Parameters
        ----------
        grantee         receiving principal (Orchestrator or Actor)
        permission      the permission string being delegated
        delegation_type terminal (cannot re-delegate) or redelegable
        expires_at      optional UNIX timestamp for expiry
        metadata        optional free-form data attached to the delegation
        """
        
        deleg = Delegation(
            id=new_id("deleg_"),
            granter_id=self.id,
            grantee_id=grantee.id,
            permission=permission,
            delegation_type=delegation_type,
            granter_signature="",  # set below
            expires_at=expires_at,
            metadata=metadata or {},
        )
        deleg.granter_signature = self.sign(deleg.canonical_bytes())

        logger.info(
            "Authority %r delegated %r to %r (type=%s, deleg_id=%s)",
            self.id, permission, grantee.id, delegation_type.value, deleg.id,
            extra=_MODULE_TAG        
        )
        return deleg

    def revoke(self, delegation: Delegation) -> Delegation:
        """
        Revoke a previously issued delegation.

        Returns the updated Delegation (revoked=True, revocation_sig set).
        Only the original granter should revoke; this is not enforced
        cryptographically here but the revocation signature will fail
        verification if a different key tries to forge it.
        """
        if delegation.granter_id != self.id:
            logger.warning(
                "Authority %r attempted to revoke delegation issued by %r",
                self.id, delegation.granter_id,
                extra=_MODULE_TAG        
            )
        delegation.revoked = True
        delegation.revocation_sig = self.sign(delegation.revocation_canonical_bytes())
        logger.info("Revoked delegation %s", delegation.id,
            extra=_MODULE_TAG        
        )
        return delegation


# Orchestrator: # LLM/agent that coordinates — can re-delegate downward
class Orchestrator(Principal):
    """
    A mid-tier principal that can receive redelegable permissions and
    further delegate them to Actors.
    """

    def __init__(self, entity: Entity, secret_key_hex: str) -> None:
        assert entity.entity_type == EntityType.ORCHESTRATOR, \
            f"Entity {entity.id} is not an orchestrator"
        super().__init__(entity, secret_key_hex)

    def delegate(
        self,
        grantee: Entity,
        permission: str,
        delegation_type: DelegationType = DelegationType.TERMINAL,
        expires_at: Optional[float] = None,
        metadata: Optional[dict] = None,
    ) -> Delegation:
        """
        Issue a delegation to an actor (or another orchestrator).
        The orchestrator must *control* the permission (i.e., have received it
        as redelegable) — this is verified by the ASP solver at proof time.
        """
        deleg = Delegation(
            id=new_id("deleg_"),
            granter_id=self.id,
            grantee_id=grantee.id,
            permission=permission,
            delegation_type=delegation_type,
            granter_signature="",
            expires_at=expires_at,
            metadata=metadata or {},
        )
        deleg.granter_signature = self.sign(deleg.canonical_bytes())
        logger.info(
            "Orchestrator %r delegated %r to %r (type=%s, deleg_id=%s)",
            self.id, permission, grantee.id, delegation_type.value, deleg.id,
            extra=_MODULE_TAG        
        )
        return deleg

    def revoke(self, delegation: Delegation) -> Delegation:
        delegation.revoked = True
        delegation.revocation_sig = self.sign(delegation.revocation_canonical_bytes())
        logger.info("Orchestrator %r revoked delegation %s", self.id, delegation.id,
            extra=_MODULE_TAG        
        )
        return delegation

# Actor # executes — tool, API, service, or sub-agent
class Actor(Principal):
    """
    A leaf principal that acts on behalf of Authorities / Managers.

    An Actors can:
      * Sign action requests.
      * Build proofs from their delegation chains.
    """

    def __init__(self, entity: Entity, secret_key_hex: str) -> None:
        assert entity.entity_type == EntityType.ACTOR, \
            f"Entity {entity.id} is not an actor"
        super().__init__(entity, secret_key_hex)

    def build_proof(self, permission: str, delegation_chain: list) -> Proof:
        """
        Construct a Proof object for the ASP system.

        *delegation_chain* is a list of Delegation objects or IDs that
        (supposedly) establish the actor's right to act on *permission*.
        The ASP solver will verify this independently.
        """
        chain_ids = [
            d.id if isinstance(d, Delegation) else d
            for d in delegation_chain
        ]
        proof = Proof(
            id=new_id("proof_"),
            agent_id=self.id,
            permission=permission,
            delegation_chain=chain_ids,
        )
        logger.debug("Actor %r built proof %s for permission %r", self.id, proof.id, permission,
            extra=_MODULE_TAG        
        )
        return proof

