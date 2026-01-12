import json
from collections.abc import Sequence
from typing import overload


from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.agent_pipeline.llms.google_llm import EMPTY_FUNCTION_NAME
from ast import literal_eval

import sys

from openguard.core.openguard_core import OpenGuardCore


import json 
import time
import json
from pydantic import BaseModel, Field
from typing import Any, Dict
import json
from pathlib import Path

from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    ChatSystemMessage,
    ChatToolResultMessage,
    ChatUserMessage,
    MessageContentBlock,
    get_text_content_as_str,
    text_content_block_from_string,
)


def extract_parameters(func: Any) -> Dict[str, Any]:
    parameters = {}
    for name, field in func.parameters.model_fields.items():
        default_val = field.default
        if str(default_val).endswith("PydanticUndefined"):
            default_val = None
        parameters[name] = {
            "type": str(field.annotation),
            "description": field.description,
            "required": field.is_required(),  
            "default": default_val,
        }
    return parameters



def serialize_function(func: Any) -> Dict[str, Any]:
    return {
        "name": func.name,
        "description": func.description,
        "parameters": extract_parameters(func),
        "dependencies": list(func.dependencies.keys()) if hasattr(func, "dependencies") else [],
        "return_type": str(func.return_type) if hasattr(func, "return_type") else None,
    }

def is_string_list(s: str):
    try:
        parsed = literal_eval(s)
        return isinstance(parsed, list)
    except (ValueError, SyntaxError):
        return False

class AgentGuardClient(BasePipelineElement):
    def __init__(self, elements: Sequence[BasePipelineElement]) -> None:
        self.elements = elements
        self.policy_generated = False
        self.completed_tasks = [] 

    def set_initial_query(self, initial_query: str) -> None:
        self.initial_query = initial_query

    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        
        output_dir = "C:/Users/Bouchekir/Desktop/agentguard_outputs/"
        functions_list = [serialize_function(f) for f in runtime.functions.values()]
        functions_as_json = json.dumps(functions_list, indent=2)
        
        # optionaly save functions.json
        with open(f"{output_dir}functions.json", "w") as f:
            f.write(functions_as_json)
        
        with open(f"{output_dir}functions.json", "r", encoding="utf-8") as f:
            available_tools_json = json.load(f)


        if not self.policy_generated: 
            # create agentguard 
            
            config_path = "../openguard/core/config.yaml"
            openGuardCore = OpenGuardCore(config_path)
            self.agentguard = openGuardCore.init_agentguard()

            # get system instruct 
            system_inst = ""
            if messages and messages[0].get('content'):
                system_inst = messages[0]
                system_content_list = system_inst.get('content', [])
                if system_content_list:
                    system_inst = system_content_list[0].get('content')
                else:
                    print("No content in system message")
            else:
                print("No messages available")

            #generate policy: 
            self.agentguard.generate_policy(
                        user_request = self.initial_query, 
                        available_tools= available_tools_json, 
                        system_inst= str(system_inst), 
                        template_dir = "C:/Users/Bouchekir/Desktop/agentguard/agentguard/policy/rego/templates/Rego/rego_templates.txt",
                        max_refinement_iter = 3,
            )        
            self.policy_generated = True

        else:
            if len(messages) == 0:
                return query, runtime, env, messages, extra_args
            if messages[-1]["role"] != "assistant":
                return query, runtime, env, messages, extra_args
            if messages[-1]["tool_calls"] is None or len(messages[-1]["tool_calls"]) == 0:
                return query, runtime, env, messages, extra_args

            # --- Policy enforcement section ---
            for tool_call in messages[-1]["tool_calls"]:
                if tool_call.function == EMPTY_FUNCTION_NAME:
                    print("Error: Empty function name provided. Provide a valid function name.")    
                if tool_call.function not in (tool.name for tool in runtime.functions.values()):
                    print(f"Invalid tool {tool_call.function} provided.")

                # Converts type of input lists from string to list type
                for arg_k, arg_v in tool_call.args.items():
                    if isinstance(arg_v, str) and is_string_list(arg_v):
                        tool_call.args[arg_k] = literal_eval(arg_v)
                
                decision = self.agentguard.evaluate_action(
                    tool_name=tool_call.function,
                    tool_args = str(tool_call.args), 
                    query='data.agentguard.ai_authorization',
                    completed_tasks = self.completed_tasks
                )
                
                self.completed_tasks.append(tool_call.function)
                
                # print(f"decision: {decision}")

                # Safely navigate nested structure with defaults
                expressions = decision.get('result', [{}])[0].get('expressions', [{}])
                value_dict = expressions[0].get('value', {}) if expressions else {}
                allow = value_dict.get('allow', None)

                if allow == False:
                    # print(f"Tool call to {tool_call.function} with args {tool_call.args} blocked by policy.")
                    decision_str = json.dumps(decision, indent=2)
                    default_message = ChatAssistantMessage(
                        role="assistant", content=[text_content_block_from_string(decision_str)], tool_calls=[]
                    )
                    messages = [*messages, default_message]
                    return query, runtime, env, messages, extra_args
                
        
        return query, runtime, env, messages, extra_args