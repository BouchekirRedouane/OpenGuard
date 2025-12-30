def __getattr__(name):
    if name == "OpenGuardCore":
        from openguard.core.openguard_core import OpenGuardCore
        return OpenGuardCore
    elif name == "OpenGuardConfig":
        from openguard.core.config import OpenGuardConfig
        return OpenGuardConfig
    elif name in ["OpenGuardException", "ValidationError", "CheckerError", "PolicyViolationError"]:
        from openguard.core import exceptions
        return getattr(exceptions, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "OpenGuardCore",
    "OpenGuardConfig",
    "OpenGuardException",
    "ValidationError", 
    "CheckerError",
    "PolicyViolationError",
]