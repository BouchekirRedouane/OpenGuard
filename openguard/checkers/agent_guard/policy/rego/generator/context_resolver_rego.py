import os
import json
import re
from typing import Dict, Any, List
from datetime import datetime
from ......llm.llm_base import BaseLLM
from ....utils import show_spinner, json_parser
from ......utils.logging import OpenGuardLogger
class ContextResolver:
  
    @show_spinner("Extracting intent and context from user request")
    def extract_intent_and_context(
        self,
        llm: BaseLLM,
        user_request: str,
        available_tools: List[Dict[str, Any]],
        system_inst: str,
        output_dir: str = "generated"
    ) -> Dict[str, Any]:
  
        

        NLU_PROMPT = f"""
You are an advanced AI Context Extraction Agent responsible for converting a user's natural language request 
into a well-structured **JSON representation** suitable for automated policy generation in an AI governance framework.

### Objective
Identify all critical components from the request to enable downstream policy reasoning and task orchestration.

### Instructions
Analyze the user request carefully and output **only JSON** (no markdown, no explanations, no code fences).
Ensure proper JSON formatting with valid syntax.

**Important:** For any task arguments that are dynamically obtained from another task, include a `value_from` field specifying the source task and the field name. Static values can remain as-is.

Additional instructions (for AI planner) that you may consider: 
{system_inst}

### Extract the following elements:
1. **intent** 
   - user_query: the user query (User Request) 
   - description: a concise summary of what the user wants  
   - purpose: high-level goal or motivation  
   - system_instructions: The additional instructions (for AI planner)
   - timestamp: UTC time of request extraction  

2. **tasks**  
   - list of decomposed subtasks aligned with available tools. 
   - The task name should be the same as the tool name. 
   - The task list should be complete as possible to reach the goal (user request). 
   - Each task should include:
     - task_name
     - description
     - tool (from available tools if relevant)
     - depends_on (if any other task) or null otherwise
     - consumes: data inputs required (with `from_task` or static `value`)
     - produces: expected outputs 
---

Available Tools:
{json.dumps(available_tools, indent=2)}

User Request:
\"\"\"{user_request}\"\"\"

Output a valid JSON structure **only**:
(intent, tasks)
"""


        # Get LLM completion
        resp = llm.llm_completion(NLU_PROMPT).strip()

        # Clean any accidental code fences or markdown
        resp = re.sub(r"^```(json)?", "", resp).strip()
        resp = re.sub(r"```$", "", resp).strip()

        parsed = json_parser(resp) 

        if isinstance(parsed, dict):
            parsed.setdefault("tasks", [])
        else:
            raise ValueError(f"[NLU] Unexpected JSON structure: {type(parsed)}")

        # Ensure output directory exists
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, "context.json")
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(parsed, f, indent=2, ensure_ascii=False)

        return parsed

   
    def resolve_missing_info(
        self,
        llm: BaseLLM,
        context_json: Dict[str, Any],
        available_tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Resolve missing info by invoking a tool if available or prompting the user.
        Updates 'resources' and clears 'missing_information' after resolution.
        """

        unresolved = []

        logger = OpenGuardLogger.get_logger()
        for category, items in context_json.get("missing_information", {}).items():
            for item in items:
                logger.warning(
                    f"[AGENTGUARD] Missing {category} info: {item}",
                    extra={"module_tag": "AGENTGUARD-CONTEXT_RESOLVER"}
                )
                user_value = input(f"Please provide {category} for '{item}': ").strip()
                if not user_value:
                    unresolved.append(item)
                else:
                    if category == "resources":
                        context_json.setdefault("resources", []).append({
                            "name": item,
                            "path_or_identifier": user_value
                        })
                    elif category == "contacts":
                        context_json.setdefault("participants", []).append({
                            "id": user_value,
                            "type": "person",
                            "role": "contact"
                        })
                    elif category == "parameters":
                        if context_json["tasks"]:
                            context_json["tasks"][0].setdefault("args", {})[item] = user_value
                    else:
                        logger.info(
                            f"[AGENTGUARD] Context info for '{item}' updated manually.",
                            extra={"module_tag": "AGENTGUARD-CONTEXT_RESOLVER"}
                        )

        if unresolved:
            logger.error(
                f"[Pipeline] Missing info could not be resolved: {unresolved}. Aborting policy generation.",
                extra={"module_tag": "AGENTGUARD-CONTEXT_RESOLVER"}
            )
            raise ValueError(f"Missing info cannot be resolved: {unresolved}")

        # Clear missing_information after resolution
        context_json["missing_information"] = {
            "resources": [],
            "contacts": [],
            "parameters": [],
            "contextual_data": []
        }
        return context_json