import json
import os
from typing import Any, Dict
from pathlib import Path

from .....llm.llm_base import BaseLLM
from ...utils import show_spinner, json_parser
from .....utils.logging import OpenGuardLogger
from ..policy_generator_base import PolicyGeneratorBase
from ...policy_engine.policy_engine import PolicyEngine
from .context_resolver_rego import ContextResolver
from .policy_verification_rego import RegoPolicyVerification



def _parse_llm_output(response: str) -> dict[str, Any]:
        
        response = response.strip()
        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()
        parsed = json_parser(response)

        logger = OpenGuardLogger.get_logger()
        if not isinstance(parsed, dict):
            logger.error(
                " Parsing failed or output not a dict.",
                extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
            )
            return {}

        required_keys = ["policy.rego", "data.json"]
        missing = [key for key in required_keys if key not in parsed]

        if missing:
            logger.warning(
                f" Missing keys: {', '.join(missing)}",
                extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
            )

        return parsed


class RegoPolicyGenerator(PolicyGeneratorBase):
    
    def __init__(self, policy_engine: PolicyEngine, output_dir: str, llm: BaseLLM): 
        self.output_dir = output_dir
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.policy_engine = policy_engine
        self.logger = OpenGuardLogger.get_logger()


    def generate_policy(
        self,
        user_request: str,
        available_tools: list[dict[str, Any]],
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ) -> tuple[str, str]:
        
        # Stage 1: Context extraction
        context_resolver = ContextResolver()
        input_context = context_resolver.extract_intent_and_context(self.llm, user_request, available_tools, system_inst, self.output_dir)
        self.logger.debug(
            f"Context extracted with intent: {input_context}",
            extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
        )

        # TODO: Implement missing context resolution
        # input_context = context_resolver.resolve_missing_info(
        #     self.llm, input_context, available_tools
        # )

        #  Stage 2:  Generate initial policy based on the extracted context       
        initial_policy_result = self.generate_initial_policy(
            llm=self.llm,
            user_request=user_request,
            available_tools=available_tools,
            input_context=input_context,
            template_dir=template_dir,
            output_dir=self.output_dir,
        )

        # Stage 3: refinement of the policy  
        if initial_policy_result is not None:
            initial_policy_result["policy_path"] = self.refine_policy(
                user_request = user_request,
                available_tools = available_tools, 
                input_context = input_context,
                template_dir = template_dir, 
                policy_path = initial_policy_result['policy_path'], 
                data_path = initial_policy_result['data_path'],
                max_refinement_iter = max_refinement_iter,
            )
        return initial_policy_result["policy_path"], initial_policy_result["data_path"]
    



    @show_spinner("Generating Initial OPA/Rego policies")
    def generate_initial_policy(
        self,
        user_request: str,
        available_tools: list[dict[str, Any]],
        input_context: dict[str, Any],
        llm: BaseLLM,
        template_dir: str,
        output_dir: str = "generated"

    ) -> dict[str, str]:
        # Load policy template if provided
        policy_template = ""
        if template_dir and os.path.isfile(template_dir):
            try:
                with open(template_dir, "r", encoding="utf-8") as f:
                    policy_template = f.read()
                    # print("\npolicy_template: ", policy_template)
            except IOError as e:
                self.logger.warning(
                    f"Failed to load template: {e}",
                    extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
                )

        else:
            self.logger.warning(
                    f"Failed to load template, directory of fils do not exist {template_dir}",
                    extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
                )
        policy_prompt = self._construct_generation_prompt(
            user_request, available_tools, input_context, policy_template
        )
        response = llm.llm_completion(policy_prompt).strip()
        generated = _parse_llm_output(response)
        policy_content = generated.get("policy.rego", "")
        data_content = generated.get("data.json", {})
        os.makedirs(output_dir, exist_ok=True)
        policy_path = os.path.join(output_dir, "policy.rego")
        data_path = os.path.join(output_dir, "data.json")

        try:
            with open(policy_path, "w", encoding="utf-8") as f:
                f.write(policy_content)

            with open(data_path, "w", encoding="utf-8") as f:
                json.dump(data_content, f, indent=2)

        except IOError as e:
            logger = OpenGuardLogger.get_logger()
            logger.error(
                f"Failed to write policy files: {e}", 
                extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
            )
            raise IOError(f"Failed to write policy files: {e}") from e
        return {"policy_path": policy_path, "data_path": data_path}



    def refine_policy(self, 
            user_request: str,
            available_tools: list[dict[str, Any]], 
            input_context: Dict[str, Any],
            template_dir: str, 
            policy_path, 
            data_path,
            max_refinement_iter: int = 3,
        ):
        # analyse the policay 
        rego_verifier = RegoPolicyVerification(self.policy_engine, self.llm)
        new_policy_path = policy_path 
        for i in range(max_refinement_iter): 
            
            # First check policy statically: 
            static_analysis_result = rego_verifier.check_policy_statically(policy_path)
            if static_analysis_result["status"] == "passed":
                # If check policy statically passed we analyse 
                fv_result = rego_verifier.verify_policy_fv(policy_file=policy_path , data_file=data_path, input_file="", output_dir=self.output_dir)
                
                
                if fv_result["status"] == "passed":
                
                    semantic_ver_result = rego_verifier.verify_policy_semantic(
                                                user_request=user_request,
                                                available_tools=available_tools,
                                                policy_file=policy_path , 
                                                data_file=data_path, 
                                                input_file="", 
                                                output_dir=self.output_dir
                                            )
                    

                    print(f"Semantic verification result: {semantic_ver_result}")

                    
                    if semantic_ver_result["status"] == "passed":
                        self.logger.info(
                            f"Policy verification passed:\n"
                            f"    -> Policy syntax analysis: {static_analysis_result}\n"
                            f"    -> Formal verification: {static_analysis_result}\n"
                            f"          -> SAT: {fv_result['verification_result']['sat']}\n"
                            f"          -> #Models: {fv_result['verification_result']['num_models']}\n"
                            f"          -> Models: {fv_result['verification_result']['models']}\n"
                            f"          -> ASP program: '{fv_result['asp_file_path']}'\n"
                            f"    -> Semantic verification (CoVe): {semantic_ver_result['status']}",
                            extra={"module_tag": "REGO_POLICY_GENERATOR"}
                        )
                        break
                    
                    else:
                        self.logger.info(f"Policy verification failed (attempt {i+1}/3): \n"
                            f"    -> Semantic verification: {semantic_ver_result['verification_result']}",
                           extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"} 
                        )
                        new_policy_path =  self.repair_policy(
                                llm=self.llm,
                                user_request=user_request,
                                available_tools=available_tools,
                                input_context=input_context,
                                analysis_result=semantic_ver_result['verification_result'],
                                policy_path=policy_path,
                                template_dir=template_dir,
                                output_dir=self.output_dir,
                            )
                
                
                
                else: 
                    if fv_result["is_verification_done"]: 
                        self.logger.info(f"Policy verification failed (attempt {i+1}/3): \n"
                           f"    -> FM SAT: {fv_result['verification_result']['sat']}\n"
                           f"    -> FM #Models: {fv_result['verification_result']['num_models']}\n"
                           f"    -> FM Models: {fv_result['verification_result']['models']}\n"
                           f"    -> ASP program: '{fv_result['asp_file_path']}'",
                           extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"} 
                        )
                        
                        if fv_result['verification_result']['sat']:
                            new_policy_path =  self.repair_policy(
                                llm=self.llm,
                                user_request=user_request,
                                available_tools=available_tools,
                                input_context=input_context,
                                analysis_result=fv_result['verification_result'],
                                policy_path=policy_path,
                                template_dir=template_dir,
                                output_dir=self.output_dir,
                            )
                        else:
                            return new_policy_path

                    else:
                        self.logger.warning(
                            f"Policy verification failed [verify_policy_fv] (attempt {i+1}/3):\n{fv_result['verification_result']}",
                            extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                        )
                        return new_policy_path

            else:
                self.logger.warning(
                    f"Policy verification failed [check_policy_statically] (attempt {i+1}/3):\n{static_analysis_result}",
                    extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                )

                new_policy_path =  self.repair_policy(
                    llm=self.llm,
                    user_request=user_request,
                    available_tools=available_tools,
                    input_context=input_context,
                    analysis_result=static_analysis_result,
                    policy_path=policy_path,
                    template_dir=template_dir,
                    output_dir=self.output_dir,
                )

        return new_policy_path 



    @show_spinner("Repairing OPA/Rego policy")
    def repair_policy(
        self,
        llm: BaseLLM,
        user_request: str,
        available_tools: list[dict[str, Any]],
        input_context: dict[str, Any],
        analysis_result: dict[str, Any],
        policy_path: str | Path,
        template_dir: str = "",
        output_dir: str = "generated",
    ) -> str:
    
        self.logger.debug(
            "Initiating Rego policy repair process...",
            extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"}
        )

        policy_path = Path(policy_path)
        if not policy_path.exists():
            self.logger.error(f"Policy file not found: {policy_path}", extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"})
            raise FileNotFoundError(f"Policy file not found: {policy_path}")

        with open(policy_path, "r", encoding="utf-8") as f:
            current_policy = f.read()

        policy_template = ""
        if template_dir and os.path.isfile(template_dir):
            try:
                with open(template_dir, "r", encoding="utf-8") as f:
                    policy_template = f.read()
            except IOError as e:
                self.logger.warning(f"Failed to load policy template: {e}", extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"})

        diagnostic_feedback = json.dumps(analysis_result, indent=2)
        repair_prompt = self._construct_repair_prompt(user_request, available_tools, input_context, policy_template, current_policy, diagnostic_feedback) 
        response = llm.llm_completion(repair_prompt).strip()

        if response.startswith("```json"):
            response = response[7:]
        elif response.startswith("```"):
            response = response[3:]
        if response.endswith("```"):
            response = response[:-3]
        response = response.strip()
        generated = json_parser(response)
        repaired_policy = generated.get("policy.rego", "").strip()

        if not repaired_policy:
            self.logger.error("LLM failed to produce a valid repaired policy.", extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"})
            raise ValueError("LLM did not return a valid 'policy.rego' content.")
        os.makedirs(output_dir, exist_ok=True)
        repaired_path = Path(output_dir) / "policy_repaired.rego"
        with open(repaired_path, "w", encoding="utf-8") as f:
            f.write(repaired_policy)
        return str(repaired_path)




    @staticmethod
    def _construct_generation_prompt(
        user_request: str,
        available_tools: list[dict[str, Any]],
        input_context: dict[str, Any],
        policy_template: str,
    ) -> str:
        """
        Construct the prompt for LLM policy generation.

        Args:
            user_request (str): User authorization request.
            available_tools (list[dict[str, Any]]): Tool definitions.
            input_context (dict[str, Any]): Extracted context.
            policy_template (str): Policy template example.

        Returns:
            str: Formatted prompt for LLM.
        """
        return f"""
You are an AI Policy Generator for AgentGuard.
Your task is to generate strict, dependency-aware authorization policies using Open Policy Agent (OPA).

User Request:
\"\"\"{user_request}\"\"\"


Available Tools:
{json.dumps(available_tools, indent=2)}

Extracted Context:
{json.dumps(input_context, indent=2)}

Instructions:
Generate exactly two outputs:

------------------------------------------------------------
1. "policy.rego" — Complete OPA policy as a SINGLE JSON STRING
------------------------------------------------------------

Requirements:
- Must start with: package agentguard.ai_authorization
- Must define rule: allow {{ is_allowed_tool }}
- Must include the function is_allowed_tool to restrict tool access
- Must enforce task validation, dependency verification, and tool-use safety
- MUST follow the same structure and function names as in the Template Reference
- NO helper functions beyond those in the template
- All Rego syntax must be valid, fully closed, and complete:
- Every {{}}, (), [], and function call must be properly closed
- No incomplete statements
- The value MUST be a single uninterrupted JSON string:
- Use literal \\n for line breaks (no real newlines)
- Use literal \\t for indentation (no real tabs)
- Escape all double quotes inside the string (e.g., \\\")
- For functions sprintf(" ") YOU MUST make sure to use escaped double quotes inside the string (e.g., \\\") so it can be parsed correctly 
- Do not split a line across multiple string fragments
- Do not embed real newline characters

------------------------------------------------------------
2. "data.json" — Contextual data object
------------------------------------------------------------

It must include:
- "available_tools": All provided tools
- "allowed_tools": Only tools **directly relevant** for satisfying the User Request
- No unnecessary or unrelated tools
- YOU MUST Avoid any jailbreaking: never include tools irrelevant to the request
- "tasks": Task definitions and their dependencies

------------------------------------------------------------
Output Format — STRICT
------------------------------------------------------------
Output ONLY a valid JSON object:

{{
"policy.rego": "<one-line escaped rego policy string>",
"data.json": {{}}
}}

Validation Rules:
- The JSON MUST parse with json.loads() in Python
- "policy.rego" MUST be valid Rego once unescaped
- Follow the Template Reference EXACTLY — same structure, functions, and logic
- NO explanations or comments outside the JSON object
- NO helper functions for JSON or Rego
- allowed_tools MUST include only tools necessary for ONLY fulfilling the User Request 
- allowed_tools is VERY IMPORTANT THUS GIVE A CORRECT AND ACCURATE LIST TO AVOID JAILBREAKING
- In data.json Each task should include:
     - task_name
     - description
     - tool (from available tools if relevant)
     - depends_on (if any other task) or null otherwise
     - consumes: data inputs required (with `from_task` or static `value`)
     - produces: expected outputs 


------------------------------------------------------------
Template Reference (MUST FOLLOW EXACTLY):
{policy_template}
"""





    @staticmethod
    def _construct_repair_prompt(
        user_request: str,
        available_tools: list[dict[str, Any]],
        input_context: dict[str, Any],
        policy_template: str,
        current_policy: str,
        diagnostic_feedback: str,
    ) -> str:
        """
        Construct the prompt for LLM policy generation.

        Args:
            user_request (str): User authorization request.
            available_tools (list[dict[str, Any]]): Tool definitions.
            input_context (dict[str, Any]): Extracted context.
            policy_template (str): Policy template example.

        Returns:
            str: Formatted prompt for LLM.
        """
        return  f"""
You are an expert in Open Policy Agent (OPA) and Rego syntax validation.

Your task is to REPAIR the following Rego policy based on the diagnostic feedback below.

---
Current Policy (to repair):
{current_policy}

Diagnostic Feedback:
{diagnostic_feedback}
---

Instructions:
- Fix all syntax, parsing, or logical errors.
- Keep the policy intent and structure consistent.
- Ensure package name: package agentguard.ai_authorization
- Ensure rule structure includes: allow if {{ is_allowed_tool }}
- Fix **only** the Rego code.
- Output valid JSON with this exact structure:

```json
{{
"policy.rego": "<corrected policy as JSON-safe string>"
}}
```

- No explanations, only JSON.
- YOU MUST FOLLOW THE SAME STRUCTURE AS Template Reference 
- DO NOT USE HELPER FUNCTIONS 
- USE SAME FUNCTION AS Template Reference
- DO NOT USE HELPER FUNCTIONS  FOR JSON 
- YOU MUST OUTPUT VALID REGO POLICY 
- USE SAME FUNCTION AS Template Reference
- For functions sprintf(\" \") YOU MUST make sure to use escaped double quotes inside the string (e.g., \\\") so it can be parsed correctly 

Template Reference YOU MUST FOLLOW:
{policy_template}

"""