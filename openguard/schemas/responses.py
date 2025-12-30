from dataclasses import dataclass, asdict
from typing import Dict, Any, List

@dataclass
class HallucinationResult:
    """Result from hallucination detection"""
    is_hallucination: bool
    confidence_score: float
    details: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class AgentGuardResult:
    """Result from agent guard policy check"""
    is_allowed: bool
    violations: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]
    action: str
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)