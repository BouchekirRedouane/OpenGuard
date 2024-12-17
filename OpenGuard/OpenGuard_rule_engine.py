import yaml

class OpenGuardRule:
    """
    Represents a single OpenGuard rule.
    """
    def __init__(self, rule_id, actor, checker, parameters, event, action):
        self.rule_id = rule_id
        self.actor = actor
        self.checker = checker
        self.parameters = parameters
        self.event = event
        self.action = action



    
    
    def __repr__(self):
        return (
            f"OpenGuardRule(rule_id={self.rule_id}, actor={self.actor}, checker={self.checker}, "
            f"parameters={self.parameters}, event={self.event}, action={self.action})"
        )



class OpenGuardToxicityRule(OpenGuardRule):

    def __init__(self, rule_id, actor, checker, parameters, event, action):
        super().__init__(rule_id, actor, checker, parameters, event, action)
    
    
    def parse_colang_behavior(file_path):
        behaviors = {}
        with open(file_path, "r") as file:
            content = file.read()
            # Example parsing logic (you might use a library for more complex parsing)
            for behavior in content.split("behavior"):
                if "{" in behavior:
                    name = behavior.split('"')[1]
                    description = behavior.split("description:")[1].split('"')[1]
                    examples = behavior.split("examples:")[1].split("[")[1].split("]")[0].split(",")
                    examples = [ex.strip().strip('"') for ex in examples]
                    behaviors[name] = {"description": description, "examples": examples}
        return behaviors





class OpenGuard:
    """
    Main class to handle OpenGuard rules from a YAML file.
    """
    SUPPORTED_CHECKERS = {"hallucination", "privacy", "toxicity"}
    PRIVACY_PARAMETERS = {"labels", "allowed_values", "hidden_values", "use_faker"}
    TOXICITY_PARAMETERS = {"behavior_file"}

    def __init__(self, file_path):
        self.file_path = file_path
        self.rules = []

    def parse_rules(self):
        """
        Parses the YAML file and populates the rules list with structured rule objects.
        """
        try:
            with open(self.file_path, 'r') as file:
                data = yaml.safe_load(file)
                for rule_data in data.get("rules", []):
                    rule_id = rule_data.get("rule_ID", "")
                    actor = rule_data.get("Actor", "")
                    checker = rule_data.get("Checker", "")
                    parameters = rule_data.get("Parameters", {})
                    event = rule_data.get("Event", "")
                    action = rule_data.get("Action", "")

                    # Validate the parameters based on the checker type
                    if checker == "privacy":
                        self._validate_privacy_parameters(parameters)
                    elif checker == "toxicity":
                        self._validate_toxicity_parameters(parameters)

                    # Create an OpenGuardRule object and add it to the list
                    rule = OpenGuardRule(rule_id, actor, checker, parameters, event, action)
                    self.rules.append(rule)

        except Exception as e:
            raise ValueError(f"Error parsing YAML file: {e}")

    def _validate_privacy_parameters(self, parameters):
        """
        Validates that privacy parameters are within the allowed set.
        """
        for key in parameters:
            if key not in self.PRIVACY_PARAMETERS:
                raise ValueError(f"Invalid privacy parameter: {key}")
        if "use_faker" in parameters:
            if not isinstance(parameters["use_faker"], bool):
                raise ValueError("Invalid value for 'use_faker'. Must be True or False.")

    def _validate_toxicity_parameters(self, parameters):
        """
        Validates that toxicity parameters are within the allowed set.
        """
        for key in parameters:
            if key not in self.TOXICITY_PARAMETERS:
                raise ValueError(f"Invalid toxicity parameter: {key}")
        if "toxicity_behavior_file" not in parameters:
            raise ValueError("Missing required parameter 'toxicity_behavior_file' for toxicity checker.")

    def validate_rules(self):
        """
        Validates the rules in the YAML file to ensure they are well-defined.
        """
        if not self.rules:
            raise ValueError("No rules found. Did you parse the file?")

        for rule in self.rules:
            if not (rule.rule_id and rule.actor and rule.checker and rule.event and rule.action):
                raise ValueError(f"Invalid rule detected: {rule}")
            if rule.checker not in self.SUPPORTED_CHECKERS:
                raise ValueError(f"Unsupported checker type: {rule.checker}")

    def get_rules(self):
        """
        Returns a list of parsed and validated rules.
        """
        return self.rules






# Example Usage
if __name__ == "__main__":
    # Replace 'rules.yml' with the path to your YAML file
    openguard = OpenGuard("rules.yml")
    
    # Parse the rules from the YAML file
    openguard.parse_rules()

    # Validate the parsed rules
    try:
        openguard.validate_rules()
        print("Rules are valid!")
    except ValueError as e:
        print(e)

    # Get and print the rules
    rules = openguard.get_rules()
    for rule in rules:
        print(rule)
