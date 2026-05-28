import logging
from rich.logging import RichHandler

logger = logging.getLogger("AgentGuard")
if not logger.handlers:
    format = "%(message)s"
    logging.basicConfig(
        format=format,
        level=logging.INFO,
        datefmt="%H:%M:%S",
        handlers=[RichHandler(show_path=False, markup=True)],
    )

from .agentguard_core import AgentGuard
from .pdp.pdp_client import PDPClient
from .pipline.policy_generatation_pipline_base import PolicyGenerationPipelineBase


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
    "PolicyGenerationPipelineBase",
    "BaseLLM",
    "OllamaLLM",
    "OpenGuardLogger",   
]


