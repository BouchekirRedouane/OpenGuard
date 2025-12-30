"""
OpenGuard - LLM Guardrails and Monitoring
"""

__version__ = "0.1.0"

# Lazy imports - only import when actually used
def __getattr__(name):
    if name == "HallucinationDetector":
        from openguard.checkers.hallucination.hallucination_detector import HallucinationDetector
        return HallucinationDetector
    elif name == "OpenGuardCore":
        from openguard.core.openguard_core import OpenGuardCore
        return OpenGuardCore
    elif name == "OpenGuardConfig":
        from openguard.core.config import OpenGuardConfig
        return OpenGuardConfig
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# Explicitly define what's available
__all__ = [
    "HallucinationDetector",
    "OpenGuardCore", 
    "OpenGuardConfig",
]