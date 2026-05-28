import abc
from .intent_types import CandidateIntent

class IntentExtractor(abc.ABC):
    @abc.abstractmethod
    def extract(self, user_text: str) -> CandidateIntent:
        pass