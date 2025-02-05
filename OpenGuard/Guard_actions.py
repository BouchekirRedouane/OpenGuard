import abc

# Abstract base class for action
class Action(abc.ABC):
    @abc.abstractmethod
    def execute(self, rule, parameters) -> str:
        """Execute the action and return a string."""
        pass

class FilteringAction:
    def execute(self, rule: str, parameters: dict) -> str:
        """
        Execute the filtering action based on the given rule and parameters.

        Args:
            rule (str): The rule to apply for filtering.
            parameters (dict): A dictionary of parameters, including "selected_output".

        Returns:
            str: The filtered output message.
        """
        # Ensure "selected_output" exists in parameters to avoid KeyError
        selected_output = parameters.get("selected_output", "No output provided")
        
        # Define the warning message in Markdown with red styling
        warning_message = '<span style="color:red;">⚠️The LLM output is likely a hallucination.</span>'
        
        # Create the filtered output message
        filtered_output = f"{selected_output}<br>{warning_message}"
        
        return filtered_output