from dataclasses import dataclass, field
from typing import Optional, Dict, Any

@dataclass
class OpenGuardConfig:
    """Configuration for OpenGuard"""
    log_level: str = "INFO"
    log_to_file: bool = True
    log_file_path: str = "logs/openguard.log"
    enable_metrics: bool = True
    max_log_size: int = 10485760  # 10MB
    backup_count: int = 5
    
    # Hallucination detector settings
    hallucination_threshold: float = 0.7
    
    # Agent guard settings
    agent_guard_strict_mode: bool = False
    
    custom_settings: Dict[str, Any] = field(default_factory=dict)