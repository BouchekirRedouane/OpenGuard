class OpenGuardException(Exception):
    """Base exception for OpenGuard"""
    pass

class ValidationError(OpenGuardException):
    """Raised when input validation fails"""
    pass

class CheckerError(OpenGuardException):
    """Raised when a checker encounters an error"""
    pass

class PolicyViolationError(OpenGuardException):
    """Raised when a policy is violated"""
    pass