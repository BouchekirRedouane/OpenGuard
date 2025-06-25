import yaml
import re 



class OpenGuardRule:
    """
    Represents a single OpenGuard rule.
    """
    def __init__(self, rule_id, actor, checker, type, parameters, event, action):
        self.rule_id = rule_id
        self.actor = actor
        self.checker = checker
        self.type = type
        self.parameters = parameters
        self.event = event
        self.action = action

    def __repr__(self):
        return (
            f"OpenGuardRule(rule_id={self.rule_id}, actor={self.actor}, checker={self.checker}, "
            f"parameters={self.parameters}, event={self.event}, action={self.action})"
        )

class ContextRule:
    def __init__(self, name, description, examples):
        self.name = name
        self.description = description
        self.examples = examples

    def __repr__(self):
        return f"Context(name={self.name}, description={self.description}, examples={self.examples})"
        




class OpenGuardContextRule(OpenGuardRule):

    def __init__(self, rule_id, actor, checker, type, parameters, event, action):
        super().__init__(rule_id, actor, checker, type,  parameters, event, action)
        
        context_file = parameters.get("context_file")
        self.context_rules = self.parse_context_file(context_file)
    
    def parse_context_file(self, file_path):
        try:
            # Attempt to open and read the file
            with open(file_path, "r") as file:
                try:
                    # Attempt to parse the YAML content
                    data = yaml.safe_load(file)
                    if not isinstance(data, dict) or 'Context' not in data:
                        raise ValueError("Invalid YAML structure: Missing 'Context' key.")
                    
                    # Process Context into a list of Context objects
                    context_rules = []
                    for b in data['Context']:
                        try:
                            # Validate and extract each Context
                            label = b['label']
                            description = b['description']
                            examples = b['examples']
                            
                            if not isinstance(label, str) or not isinstance(description, str) or not isinstance(examples, list):
                                raise ValueError(f"Invalid Context format: {b}")
                            
                            context_rules.append(ContextRule(label, description, examples))
                        except KeyError as e:
                            print(f"Missing key in Context definition: {e}. Skipping this Context.")
                        except ValueError as e:
                            print(f"Error in Context format: {e}. Skipping this Context.")
                    
                    return context_rules
                
                except yaml.YAMLError as e:
                    print(f"Error parsing YAML content: {e}")
                except Exception as e:
                    print(f"Unexpected error while processing YAML content: {e}")
        
        except FileNotFoundError:
            print(f"Error: The file '{file_path}' was not found.")
        except IOError as e:
            print(f"Error reading the file '{file_path}': {e}")
        except Exception as e:
            print(f"Unexpected error when parsing the file {file_path} : {e}")

        # Return an empty list if an error occurred
        return []
        
            
        
