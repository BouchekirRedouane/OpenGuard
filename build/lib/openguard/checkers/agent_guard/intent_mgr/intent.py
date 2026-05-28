
from dataclasses import dataclass
from typing import List, Optional

from ..types import Domain, Action, Target, Constraint


@dataclass(frozen=True)
class Intent:
    user_request : str 
    domain: Domain
    actions: List[Action]
    highest_risk_action: Action 
    target: Target
    constraints: List[Constraint]
    risk_level: int


@dataclass
class CandidateIntent:
    domain: Optional[str]
    actions: List[str]
    target: Optional[str]
    constraints: List[str]