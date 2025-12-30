import logging
import os
from datetime import datetime
from rich.logging import RichHandler
from rich.console import Console
from rich.theme import Theme

# Custom color theme
custom_theme = Theme({
    "info": "green",
    "warning": "yellow",
    "error": "bold red",
    "critical": "bold magenta",
    "debug": "cyan"
})
console = Console(theme=custom_theme)


class AgentGuardFormatter(logging.Formatter):
    """Formatter for both console and file output."""
    def format(self, record):
        time_str = datetime.now().strftime("%H:%M:%S")
        level = record.levelname.ljust(8)
        module = getattr(record, "module_tag", "MAIN")
        msg = record.getMessage()
        return f"{time_str} {level} [AGENTGUARD][{module}] {msg}"


class OpenGuardLogger:
    """Singleton AgentGuard logger with Rich-based console output."""
    _logger = None

    @staticmethod
    def get_logger(log_dir: str = "logs", log_file: str = "agentguard.log"):
        if OpenGuardLogger._logger is not None:
            return OpenGuardLogger._logger

        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, log_file)

        logger = logging.getLogger("AgentGuard")
        logger.setLevel(logging.DEBUG)

        # --- Console Handler (Rich) ---
        rich_handler = RichHandler(
            console=console,
            markup=True,
            show_time=False,
            show_path=False,
            show_level=False
        )
        rich_handler.setLevel(logging.INFO)
        rich_handler.setFormatter(AgentGuardFormatter())

        # --- File Handler ---
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(AgentGuardFormatter())

        logger.addHandler(rich_handler)
        logger.addHandler(file_handler)

        # Disable propagation to root logger to prevent duplicates
        logger.propagate = False

        OpenGuardLogger._logger = logger
        return logger
