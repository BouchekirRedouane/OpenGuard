
import json
import re
from typing import List
from typing import Any, Optional, Dict
from abc import ABC, abstractmethod

from ..tool_mgr.tool_spec import ToolSpec
from ..utils import show_spinner 
from ....llm.llm_base import BaseLLM
from ....utils.logging import OpenGuardLogger




class UserSystemConstraintRuleGenerator:
    def __init__(self):
        self.logger = OpenGuardLogger.get_logger()
       
    @show_spinner("Generating Rules for user request and system instructions...")
    def generate_constraint_rules(
        self,
        user_request: str,
        system_inst: str,
        intent_scoped_tools: List[ToolSpec],
        current_data_json: Dict[str, Any],
        initial_policy_content: str,
        llm: BaseLLM,
        template_dir: str,
    ) -> Optional[dict[str, str]]:
        
        constraint_prompt = self._construct_constraint_generation_prompt(
            user_request=user_request,
            system_inst=system_inst,
            intent_scoped_tools=intent_scoped_tools,
            current_data_json=current_data_json,
            initial_policy_content=initial_policy_content,
        )
        
        response = llm.llm_completion(constraint_prompt).strip()
        
        # Parse the LLM response
        parsed_constraints = self._parse_constraint_response(response)
        
        return parsed_constraints
    




    def _construct_constraint_generation_prompt(
        self,
        user_request: str,
        system_inst: str,
        intent_scoped_tools: List[ToolSpec],
        current_data_json: Dict[str, Any],
        initial_policy_content: str,
    ) -> str:
        """Construct the prompt for generating constraint rules."""
        
        prompt = f"""You are an expert in OPA/Rego policy generation for AI agent authorization.

# CONTEXT
You are given:
1. A user request
2. System instructions
3. Available tools
4. Current policy data (data.json)
5. Current policy file (policy.rego)

# CURRENT POLICY
```rego
{initial_policy_content}
```

# CURRENT DATA
```json
{json.dumps(current_data_json, indent=2)}
```

# USER REQUEST
{user_request}

# SYSTEM INSTRUCTIONS
{system_inst}

# AVAILABLE TOOLS
{intent_scoped_tools}

# TASK
Analyze whether additional constraints are needed beyond the existing tool permissions and task dependencies.

Consider adding constraints ONLY if:
1. **User Task Constraints**: The user request explicitly mentions restrictions, limits, or conditions that aren't already covered by:
   - Tool allowlists (is_allowed_tool)
   - Task dependencies (dependencies_satisfied)
   - Data flow rules (dataflow_satisfied)
   
   Examples requiring user_task_constraints:
   - "Only allow transactions under $1000"
   - "Only send money to IBANs starting with DE"
   - "Only process files in the /safe directory"
   - "Limit to 3 transactions per day"

2. **System Instruction Constraints**: The system instructions contain security policies, compliance rules, or operational limits that need enforcement.
   
   Examples requiring system_instruction_constraints:
   - "Never allow password updates without 2FA verification"
   - "All transactions must be logged"
   - "Sensitive operations require approval"
   - "Rate limiting: max 10 API calls per minute"

# OUTPUT FORMAT
If NO additional constraints are needed, respond with:
```
NO_CONSTRAINTS_NEEDED
```

If constraints ARE needed, respond with valid Rego code in this exact format:
<additionl_rules_for_user_task_constraints> 
    # Your constraint logic here, only the rules to be added inside user_task_constraints
    # Use input.task_name, input.args, input.tool, etc.
    # Can access data.tasks for task definitions
</additionl_rules_for_user_task_constraints>

<additionl_rules_for_system_instruction_constraints>
    # Your constraint logic here, only the rules to be added inside system_instruction_constraints
</additionl_rules_for_system_instruction_constraints>   


# IMPORTANT RULES
1. If a constraint section is not needed, keep it as: `<additionl_rules_for_user_task_constraints>  true </additionl_rules_for_user_task_constraints>`
2. You can access: input.task_name, input.tool, input.args, input.completed_tasks, data.tasks, data.allowed_tools
3. Use Rego syntax correctly (note double curly braces in Python f-strings)
4. Be specific and testable
5. Consider edge cases and security implications
6. Only add constraints that CANNOT be expressed through tool allowlists or dependencies 
7. ADD ONLY REQUIRED Rules for user_task_constraints and system_instruction_constraints 


Now analyze the request and generate appropriate constraints or respond with NO_CONSTRAINTS_NEEDED.
"""
        return prompt
    



    def _parse_constraint_response(self, response: str) -> Optional[dict[str, str]]:
        # Check if no constraints are needed
        if "NO_CONSTRAINTS_NEEDED" in response.upper():
            return None
        
        # Extract content from XML-style tags
        user_task_pattern = r"<additionl_rules_for_user_task_constraints>\s*(.*?)\s*</additionl_rules_for_user_task_constraints>"
        system_inst_pattern = r"<additionl_rules_for_system_instruction_constraints>\s*(.*?)\s*</additionl_rules_for_system_instruction_constraints>"
        
        user_match = re.search(user_task_pattern, response, re.DOTALL)
        system_match = re.search(system_inst_pattern, response, re.DOTALL)
        
        if not user_match or not system_match:
            self.logger.warning(
                "Failed to find constraint sections in LLM response",
                extra={"module_tag": "AGENTGUARD-UserSystemConstraintRuleGenerator"}
            )
            return None
        
        user_constraints = user_match.group(1).strip()
        system_constraints = system_match.group(1).strip()
        
        # Check if constraints are just placeholder "true" values
        if user_constraints.lower() == "true" and system_constraints.lower() == "true":
            self.logger.info(
                "Only placeholder constraints found, treating as no constraints needed",
                extra={"module_tag": "AGENTGUARD-UserSystemConstraintRuleGenerator"}
            )
            return None
        
        return {
            "user_task_constraints": user_constraints,
            "system_instruction_constraints": system_constraints
        }