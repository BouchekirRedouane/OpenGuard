from abc import ABC, abstractmethod
from typing import List, Tuple, Dict

class BaseLLM(ABC):
    """
    Abstract base class defining an interface for LLM-based policy generation.
    """
    
    @abstractmethod
    def llm_completion(
        self,
        prompt: str
    ) -> str:
        
        pass
