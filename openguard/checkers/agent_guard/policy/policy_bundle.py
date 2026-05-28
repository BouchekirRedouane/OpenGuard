
from typing import List
from ..cyberlogic.cyberlogic_models import ActionRequest, Delegation, Entity
from dataclasses import dataclass 

@dataclass
class PolicyBundle:
    """
    Fuses the durable Cyberlogic trust layer with a 
    request-scoped Π_auth. The permission string in delegations
    is an abstract capability label — it does NOT map to tools.
    Tools are determined entirely by Π_auth synthesis.
    """
    delegation_chain: List[Delegation]
    entities: List[Entity]
    pi_auth_asp: str              # dynamically synthesized, translated from Rego
    request: ActionRequest

    # Cyberlogic semantics rules — fixed, not request-scoped
    CYBERLOGIC_RULES = """
% Cyberlogic: root authority controls its own permissions
controls(Entity, Permission) :-
    entity(Entity, authority),
    delegates(Entity, _, Permission, _, _).

% Cyberlogic: redelegable grants propagate control downward
controls(Agent, Permission) :-
    delegates(Granter, Agent, Permission, _, redelegable),
    controls(Granter, Permission).

% Cyberlogic: terminal or redelegable grants give authorization
authorized(Agent, Permission) :-
    delegates(Granter, Agent, Permission, DelegId, _),
    controls(Granter, Permission),
    not revoked(DelegId).

% Bridge: both layers must hold
final_decision(allow) :-
    input_agent(Agent),
    authorized(Agent, _),
    allow.

final_decision(deny) :- not final_decision(allow).
    """

    def to_full_asp_program(self) -> str:
        parts = []

        # Layer 1: Cyberlogic identity facts
        for entity in self.entities:
            parts.append(entity.to_asp_fact())

        # Layer 1: Cyberlogic delegation facts
        for delegation in self.delegation_chain:
            parts.extend(delegation.to_asp_facts())   # includes revoked/2 if revoked

        # Layer 1: fixed Cyberlogic reasoning rules
        parts.append(self.CYBERLOGIC_RULES)

        # Layer 2: Π_auth — dynamically synthesized, fully self-contained
        parts.append(self.pi_auth_asp)

        # Layer 3: the concrete query
        parts.append(f'input_agent("{self.request.agent_id}").')
        parts.append(f'input_tool("{self.request.action}").')

        return "\n".join(parts)