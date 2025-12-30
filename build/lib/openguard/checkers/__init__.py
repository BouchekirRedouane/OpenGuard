def __getattr__(name):
    if name == "HallucinationDetector":
        from openguard.checkers.hallucination.hallucination_detector import HallucinationDetector
        return HallucinationDetector
    elif name == "AgentGuard":
        from openguard.checkers.agent_guard import AgentGuard
        return AgentGuard
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["HallucinationDetector", "AgentGuard"]