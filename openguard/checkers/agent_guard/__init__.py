import logging
from rich.logging import RichHandler

# ---------------------------------------------------------------------------
# Configure package-wide logger
# ---------------------------------------------------------------------------
logger = logging.getLogger("AgentGuard")
if not logger.handlers:
    format = "%(message)s"
    logging.basicConfig(
        format=format,
        level=logging.INFO,
        datefmt="%H:%M:%S",
        handlers=[RichHandler(show_path=False, markup=True)],
    )

from .agentguard import AgentGuard
from .pdp.pdp_client import PDPClient
from .policy.policy_generator_base import PolicyGeneratorBase


# ---------------------------------------------------------------------------
# LLM backends (optional imports)
# These may include base class + specific provider implementations
# ---------------------------------------------------------------------------
try:
    from ...llm.llm_base import BaseLLM
    from ...llm.llm_ollama import OllamaLLM
    from ...utils.logging import OpenGuardLogger

except ImportError:
    # If not all backends are installed, fail gracefully
    logger.warning("Some LLM backends are unavailable (OpenAI, Ollama, etc.)")

# ---------------------------------------------------------------------------
# Public symbols
# ---------------------------------------------------------------------------
__all__ = [
    "AgentGuard",
    "PDPClient",
    "PolicyGeneratorBase",
    "BaseLLM",
    "OllamaLLM",
    "OpenGuardLogger",   
]


