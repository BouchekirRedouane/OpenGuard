from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Sequence


class PolicyEngine(ABC):
    
    @abstractmethod
    def __init__(self, *args, **kwargs) -> None:
        raise NotImplementedError

    
    @abstractmethod
    def _verify(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def check_policy_statically(self, policy_file: str | Path):
        raise NotImplementedError

    @abstractmethod
    def parse_policy(self, policy_file: str | Path) -> Optional[Dict[str, Any]]:
        raise NotImplementedError


    @abstractmethod
    def evaluate(
        self,
        policy_files: Sequence[str | Path],
        data_files: Sequence[str | Path],
        input_str: str,
        query: Optional[str] = None,
        **kwargs
    ) -> Any:
        raise NotImplementedError

    