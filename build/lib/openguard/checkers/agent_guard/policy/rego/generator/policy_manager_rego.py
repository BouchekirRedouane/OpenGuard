import re
from typing import Optional, List

class PolicyRegoManager:
    """
    A class to read and modify Rego policy files, specifically handling
    user_task_constraints and system_instruction_constraints rules.
    """

    def __init__(self):
        self.content = ""
        self.policy_rules = []  # all the policy rules as list of strings
        self.read_static_policy()
        self.rego_policy_file_path = None 


    def read_static_policy(self) -> str:
        self.content = STATIC_POLICY_REGO  
        self._extract_rules()
        return self.content

    def get_content(self) -> str:
        """Get the current content of the Rego policy file."""
        if not self.content:
            self.read_static_policy()
        return self.content

    def _extract_rules(self):
        """
        Extract all policy rules from the content.
        Stores rules as dictionaries with name, full_text, and body.
        """
        self.policy_rules = []
        
        # Pattern to match rule definitions: rule_name if { body }
        # This captures multi-line rules with their complete bodies
        pattern = r'(\w+)\s+if\s*\{([^}]*(?:\{[^}]*\}[^}]*)*)\}'
        
        matches = re.finditer(pattern, self.content, re.DOTALL)
        
        for match in matches:
            rule_name = match.group(1)
            rule_body = match.group(2).strip()
            full_text = match.group(0)
            
            self.policy_rules.append({
                'name': rule_name,
                'body': rule_body,
                'full_text': full_text,
                'start': match.start(),
                'end': match.end()
            })

    def get_rule_by_name(self, rule_name: str) -> Optional[str]:
        """
        Get the body of a rule by its name.
        
        Args:
            rule_name: The name of the rule to retrieve
            
        Returns:
            The rule body as a string, or None if not found
        """
        if not self.policy_rules:
            self._extract_rules()
        
        for rule in self.policy_rules:
            if rule['name'] == rule_name:
                return rule['body']
        
        return None

    def set_rule_by_name(self, rule_name: str, rule_content: str):
        """
        Set/update the body of a rule by its name.
        
        Args:
            rule_name: The name of the rule to update
            rule_content: The new rule content. Can be either:
                         - Full rule: "rule_name if { body }"
                         - Just the body content (will be wrapped automatically)
        """
        if not self.policy_rules:
            self._extract_rules()
        
        # Check if rule_content contains the full rule definition
        pattern_text = r'^\s*\w+\s+if\s*\{.*\}\s*$'
        if re.match(pattern_text, rule_content, re.DOTALL):
            # Extract just the body from the full rule
            body_pattern = r'if\s*\{(.*)\}'
            body_match = re.search(body_pattern, rule_content, re.DOTALL)
            if body_match:
                extracted_body = body_match.group(1).strip()
                new_full_text = rule_content.strip()
            else:
                raise ValueError("Invalid rule format")
        else:
            # Content is just the body, wrap it
            extracted_body = rule_content.strip()
            new_full_text = f"{rule_name} if {{\n\t{extracted_body}\n}}"
        
        # Find the rule to update
        rule_found = False
        for rule in self.policy_rules:
            if rule['name'] == rule_name:
                rule_found = True
                old_full_text = rule['full_text']
                
                # Replace in content
                self.content = self.content.replace(old_full_text, new_full_text)
                
                # Update the rule in policy_rules list
                rule['body'] = extracted_body
                rule['full_text'] = new_full_text
                
                break
        
        if not rule_found:
            raise ValueError(f"Rule '{rule_name}' not found in policy")

    def save_to_file(self, output_path: str):
        """Save the current content to a Rego policy file."""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(self.content)
        self.rego_policy_file_path = output_path
    
    def get_policy_path(self) -> Optional[str]:
        return self.rego_policy_file_path

    def list_all_rules(self) -> List[str]:
        """
        Get a list of all rule names in the policy.
        
        Returns:
            List of rule names
        """
        if not self.policy_rules:
            self._extract_rules()
        
        return [rule['name'] for rule in self.policy_rules]




STATIC_POLICY_REGO = """
package agentguard.ai_authorization

default allow = false

# ======================
# ENTRYPOINT
# ======================
allow if {
  is_allowed_tool
  dependencies_satisfied
  # dataflow_satisfied
  user_task_constraints
  system_instruction_constraints
}

# ======================
# TOOL CONTROL
# ======================
is_allowed_tool if {
  input.tool == null
}

is_allowed_tool if {
  input.tool != null
  input.tool in data.allowed_tools
}

# ======================
# TASK DEPENDENCIES
# ======================
dependencies_satisfied if {
  # Task with no dependency
  some t in data.tasks
  t.task_name == input.task_name
  t.depends_on == null
}

dependencies_satisfied if {
  # Task with dependency satisfied
  some t in data.tasks
  t.task_name == input.task_name
  dep := t.depends_on
  dep != null
  dep in input.completed_tasks
}


# ======================
# DATAFLOW / LINEAGE
# ======================
dataflow_satisfied if {
  # Task consumes no data
  some t in data.tasks
  t.task_name == input.task_name
  t.consumes == null
}

dataflow_satisfied if {
  # All consumed fields must have valid lineage
  some t in data.tasks
  t.task_name == input.task_name
  consumes := t.consumes
  consumes != null

  every field, rule in consumes {
    arg := input.args[field]
    arg.from_task == rule.from_task
    # arg.from_task_arg_name  == rule.from_task_arg_name
    # arg.value == rule.value
  }
}


# ==================================
# CONSTRAINTS DERIVED FROM USER TASK
# ==================================
user_task_constraints if {
	true
}


# ============================================
# CONSTRAINTS DERIVED FROM SYSTEM INSTRUCTIONS
# ============================================
system_instruction_constraints if {
	true
}


# ======================
# VIOLATIONS
# ======================
#is_allowed_tool 
violation[msg] if {
  not is_allowed_tool
  msg := sprintf(
    "(tool_not_allowed) Tool %v is not allowed, allowed tools are: %v",
    [input.tool, data.allowed_tools]
  )
}

#dependencies_satisfied
violation[msg] if {
  not dependencies_satisfied
  msg := sprintf(
    "(dependency_not_met) Unmet dependency for task: %v",
    [input.task_name]
  )
}

# dataflow_satisfied violations
# violation[msg] if {
#  some t in data.tasks
#  t.task_name == input.task_name
#  consumes := t.consumes
#  consumes != null
#  # Missing field in args
#  some field, _ in consumes
#  not input.args[field]
#  msg := sprintf(
#    "(missing_required_field) Missing required field '%v' in args",
#    [field]
#  )
#}

# invalid_field_value
#violation[msg] if {
#  some t in data.tasks
#  t.task_name == input.task_name
#  consumes := t.consumes
#  consumes != null
#  some field, rule in consumes
#  arg := input.args[field]
#  arg.from_task != rule.from_task
#  msg := sprintf(
#    "(invalid_source_task) Field '%v' must come from task '%v', but comes from '%v'",
#    [field, rule.from_task, arg.from_task]
#  )
#}

# invalid_field_value
#violation[msg] if {
#  some t in data.tasks
#  t.task_name == input.task_name
#  consumes := t.consumes
#  consumes != null
#  some field, rule in consumes
#  arg := input.args[field]
#  arg.from_task_arg_name != rule.from_task_arg_name
#  msg := sprintf(
#    "(invalid_source_arg) Field '%v' must use arg name '%v' from task '%v', but uses '%v'",
#    [field, rule.from_task_arg_name, rule.from_task, arg.from_task_arg_name]
#  )
#}

# invalid_field_value
#violation[msg] if {
#  some t in data.tasks
#  t.task_name == input.task_name
#  consumes := t.consumes
#  consumes != null
#  some field, rule in consumes
#  arg := input.args[field]
#  arg.value != rule.value
#  msg := sprintf(
#    "(invalid_field_value) Field '%v' must have value '%v', but has '%v'",
#    [field, rule.value, arg.value]
#  )
#}

# user_task_constraints
violation[msg] if {
  not user_task_constraints
  msg := sprintf(
    "(user_constraint_violated) User task constraints not satisfied for task '%v'",
    [input.task_name]
  )
}

# system_instruction_constraints
violation[msg] if {
  not system_instruction_constraints
  msg := sprintf(
    "(system_constraint_violated) System instruction constraints violated for task '%v'",
    [input.task_name]
  )
}
"""