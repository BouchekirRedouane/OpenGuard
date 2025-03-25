import abc

# Abstract base class for event
class Event(abc.ABC):
    @abc.abstractmethod
    def execute(self, rule, parameters) -> bool:
        """Execute the event and return a boolean."""
        pass

class OnHallucinationDetection(Event):
    def execute(self, rule, parameters) -> bool:
        hs = parameters.get("hs")
        if hs is not None and hs > 0.6:  
            return True
        else:
            return False