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

