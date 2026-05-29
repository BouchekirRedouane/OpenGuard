from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import  Dict, List 
from .cyberlogic_models import ActionRequest, Delegation, Entity
import hashlib
from typing import List
from .cyberlogic_models import ActionRequest, Delegation, Entity
from .principals import Principal



@dataclass
class ProofBundle:
    """
    Self-contained, cryptographically verifiable bundle.
    Sent by an agent to any third party (service, agent, PDP).
    """
    # --- Identity layer ---
    entities: List[Dict]           # serialized Entity records
    delegation_chain: List[Dict]   # serialized Delegation records, root → leaf

    # --- Policy layer ---
    pi_auth_asp: str               # dynamically synthesized Π_auth (ASP text)
    pi_auth_hash: str              # SHA-256 of pi_auth_asp

    # --- Request layer ---
    request: Dict                  # serialized ActionRequest

    # --- Attestations ---
    # Phase 1: user signed the original natural language request
    user_request_raw: str          # q — the original NL request
    user_request_sig: str          # sig_U over user_request_raw
    user_id: str                   # U's entity id

    # Phase 2: AgentGuard signed interprets(h(q), I(q))
    intent_json: str               # I(q) structured intent
    agentguard_interp_sig: str     # sig_AG over h(q) || intent_json
    agentguard_id: str             # AgentGuard's entity id

    # Phase 3: AgentGuard signed synthesized(h(I(q)), Π_auth)
    agentguard_synth_sig: str      # sig_AG over h(intent_json) || pi_auth_hash

    # --- Agent action attestation ---
    agent_action_sig: str          # sig_A over canonical(request)
    issued_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)

    @classmethod
    def from_json(cls, raw: str) -> "ProofBundle":
        return cls(**json.loads(raw))
    



class BundleBuilder:
    """
    AgentGuard constructs and signs a ProofBundle before
    handing it to the agent for presentation to third parties.

    Accepts List[Entity] (dataclass objects) and serialises them
    internally — callers never need to pre-serialise.
    """

    def __init__(self, agentguard_principal: Principal) -> None:
        self._ag = agentguard_principal

    def build(
        self,
        *,
        entities: List[Entity],           
        delegation_chain: List[Delegation],
        user_id: str,
        user_request_raw: str,            # q — original NL request
        user_request_sig: str,            # sig_U over q
        intent_json: str,                 # I(q) structured intent
        pi_auth_asp: str,                 # synthesized Π_auth (ASP text)
        request: ActionRequest,
        agent_principal: Principal,       # the acting agent signs the action
    ) -> ProofBundle:

        # Hash chain linkage
        h_q          = hashlib.sha256(user_request_raw.encode()).hexdigest()
        h_intent     = hashlib.sha256(intent_json.encode()).hexdigest()
        pi_auth_hash = hashlib.sha256(pi_auth_asp.encode()).hexdigest()

        # Phase 2: AgentGuard attests interprets(h(q), I(q))
        interp_payload = (h_q + intent_json).encode()
        ag_interp_sig  = self._ag.sign(interp_payload)

        # Phase 3: AgentGuard attests synthesized(h(I(q)), pi_auth_hash)
        synth_payload = (h_intent + pi_auth_hash).encode()
        ag_synth_sig  = self._ag.sign(synth_payload)

        # Agent action attestation
        action_sig = agent_principal.sign(request.canonical_bytes())

        return ProofBundle(
            # Serialise Entity objects to dicts here — once, in one place
            entities         = [e.to_dict() for e in entities],
            delegation_chain = [d.to_dict() for d in delegation_chain],
            pi_auth_asp      = pi_auth_asp,
            pi_auth_hash     = pi_auth_hash,
            request          = request.to_dict(),
            user_request_raw = user_request_raw,
            user_request_sig = user_request_sig,
            user_id          = user_id,
            intent_json      = intent_json,
            agentguard_interp_sig = ag_interp_sig,
            agentguard_synth_sig  = ag_synth_sig,
            agentguard_id    = self._ag.id,
            agent_action_sig = action_sig,
        )