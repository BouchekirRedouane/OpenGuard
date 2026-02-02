import json
import os
from typing import Any, Dict
from pathlib import Path
from xml.parsers.expat import errors

from click import Tuple


from .....llm.llm_base import BaseLLM 
from ...utils import show_spinner, json_parser
from .....utils.logging import OpenGuardLogger
from ..policy_generator_base import PolicyGeneratorBase
from ...policy_engine.policy_engine import PolicyEngine
from .generator.context_resolver_rego import ContextResolver
from .policy_verification_rego import RegoPolicyVerification


from .generator.policy_manager_rego import PolicyRegoManager
from .generator.data_policy_manager_rego import RegoDataManager
from .generator.policy_refinement_rego import RegoPolicyRefinment
from .generator.user_system_constraints_generator_rego import UserSystemConstraintRuleGenerator 


class RegoPolicyGenerator(PolicyGeneratorBase):
    
    def __init__(self, policy_engine: PolicyEngine, output_dir: str, llm: BaseLLM): 
        self.output_dir = output_dir
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        self.llm = llm
        self.policy_engine = policy_engine
        self.logger = OpenGuardLogger.get_logger()
        self.rego_policy_manager =PolicyRegoManager()
        # self.rego_data_manager = None 


    def generate_policy(
        self,
        user_request: str,
        available_tools: list[dict[str, Any]],
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ) :
    
        # TODO: Impelement Intent and Context Extraction 
        # Stage 1: Context extraction
        # context_resolver = ContextResolver()
        # input_context = context_resolver.extract_intent_and_context(self.llm, user_request, available_tools, system_inst, self.output_dir)
        # self.logger.debug(
        #    f"Context extracted with intent: {input_context}",
        #     extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
        # )       
        # input_context = context_resolver.resolve_missing_info(
        #     self.llm, input_context, available_tools
        # )

        #  Stage:  Use static policy and generate data.json     
        initial_policy_content = self.rego_policy_manager.get_content() 
        
        initial_rego_data = self.generate_initial_rego_data(
            user_request=user_request,
            system_inst = system_inst,
            available_tools=available_tools,
            initial_policy_content = initial_policy_content,
            llm=self.llm,
            template_dir=template_dir
        )
        self.rego_data_manager = RegoDataManager(initial_rego_data)
        
        # TODO: need to handle data.json errors
        
        
        # TODO: need to add rules related to user_request
        # TODO: need to add rules related to system_inst
        user_system_constraints_gen =  UserSystemConstraintRuleGenerator()
        user_system_policy_rules =  user_system_constraints_gen.generate_constraint_rules(
            user_request=user_request,
            system_inst= system_inst,
            available_tools = available_tools ,
            current_data_json = self.rego_data_manager.get_data(),
            initial_policy_content = self.rego_policy_manager.get_content(), 
            llm = self.llm, 
            template_dir= "" 
        )
        if user_system_policy_rules: 
          user_task_constraints = user_system_policy_rules.get("user_task_constraints")
          system_instruction_constraints = user_system_policy_rules.get("system_instruction_constraints")
          print("OK1")
          if user_task_constraints:
            print("OK2")
            self.rego_policy_manager.set_rule_by_name(
                rule_name="user_task_constraints",
                rule_content=user_task_constraints
            )

          if system_instruction_constraints:
            print("OK3")
            self.rego_policy_manager.set_rule_by_name(
                rule_name="system_instruction_constraints",
                rule_content=system_instruction_constraints
            )
        
        rego_policy_refinement = RegoPolicyRefinment(
            policy_manager=self.rego_policy_manager,
            data_manager=self.rego_data_manager,
            llm=self.llm
        ) 

        # TODO: Add timestamp to file names to avoid overwriting
        rego_data_file_path = os.path.join(self.output_dir, "data.json")
        self.rego_data_manager.save_to_file(rego_data_file_path)
        rego_policy_file_path = os.path.join(self.output_dir, "policy.rego")
        self.rego_policy_manager.save_to_file(rego_policy_file_path)


        # Initialize Rego verifier
        rego_verifier = RegoPolicyVerification(self.policy_engine, self.llm)


        for i in range(max_refinement_iter):
            # First we'll check if the data policy is valid
            data_task_dependencies_res = rego_verifier.check_data_task_dependencies(
                rego_data_management=self.rego_data_manager
            )

    

            if data_task_dependencies_res["status"] == "passed":
                
                static_analysis_result = rego_verifier.check_policy_statically(
                    policy_file = rego_data_file_path,
                )
            
                if static_analysis_result["status"] == "passed":
                    # Formal Verification
                    fv_result = rego_verifier.verify_policy_fv(
                        policy_file=rego_policy_file_path , 
                        data_file=rego_data_file_path, 
                        input_file="", 
                        output_dir=self.output_dir
                    )

                    if fv_result["status"] == "passed":
                        # Semantic Verification (CoV) can be added here
                        semantic_ver_result = rego_verifier.verify_policy_semantic(
                                                    user_request=user_request,
                                                    available_tools=available_tools,
                                                    policy_file=rego_policy_file_path , 
                                                    data_file= rego_data_file_path, 
                                                    input_file="", 
                                                    output_dir=self.output_dir
                                                ) 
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
                            self.logger.warning(
                                f"Policy verification failed [verify_policy_semantic] (attempt {i+1}/3):\n{semantic_ver_result['status']}",
                                extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                            )
                            # TODO: implement repair logic here


                    # case formal verification failed
                    elif fv_result["status"] == "failed":
                        self.logger.info(f"Policy verification failed (attempt {i+1}/3): \n"
                            f"    -> FM SAT: {fv_result['verification_result']['sat']}\n"
                            f"    -> FM #Models: {fv_result['verification_result']['num_models']}\n"
                            f"    -> FM Models: {fv_result['verification_result']['models']}\n"
                            f"    -> ASP program: '{fv_result['asp_file_path']}'",
                            extra={"module_tag": "AGENTGUARD-REGO_POLICY_GENERATOR"} 
                            )
                        # TODO: implement repair logic here



                    # case error during formal verification 
                    else: 
                        self.logger.warning(
                                f"Policy verification failed [verify_policy_fv] (attempt {i+1}/3):\n{fv_result['verification_result']}",
                                extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                            ) 
                        raise Exception(f"Policy verification failed [verify_policy_fv] (attempt {i+1}/3):\n{fv_result['verification_result']}")
                    

                # case syntax analysis failed       
                else:
                    self.logger.warning(
                        f"Policy verification failed [check_policy_statically] (attempt {i+1}/3):\n{static_analysis_result}",
                        extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                    )
                    # TODO: implement repair logic here
            
            # case data policy is dependency invalid
            else:
                self.logger.warning(
                        f"Policy verification failed [check_data_task_dependencies] (attempt {i+1}/3):\n{data_task_dependencies_res}",
                        extra={"module_tag": "AGENTGUARD-POLICY_GENERATOR"}
                    )
                
                repaired_data = rego_policy_refinement.refine_policy(
                    llm=self.llm,
                    user_request=user_request,
                    system_inst=system_inst,
                    available_tools=available_tools,
                    error_type="data_task_dependencies",
                    analysis_result={"errors": errors}
                )
                self.rego_data_manager.set_data(repaired_data)

        return self.rego_policy_manager, self.rego_data_manager 


  
        
    @show_spinner("Generating OPA/Rego Policy Data...") 
    def generate_initial_rego_data(
        self,
        user_request: str,
        system_inst: str,
        available_tools: list[dict[str, Any]],
        initial_policy_content : str,
        llm: BaseLLM,
        template_dir: str,
    ) -> str:
        
        # Load data_policy template if provided
        data_policy_template = ""
        if template_dir and os.path.isfile(template_dir):
            try:
                with open(template_dir, "r", encoding="utf-8") as f:
                    data_policy_template = f.read()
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
        
        data_policy_gen_prompt = self._construct_data_generation_prompt(
            user_request = user_request,
            system_inst = system_inst,
            available_tools = available_tools,
            initial_policy_content = initial_policy_content,
            data_policy_template = data_policy_template,
        )        
        response = llm.llm_completion(data_policy_gen_prompt).strip()
        return response
    



    @staticmethod
    def _construct_data_generation_prompt(
        user_request: str,
        system_inst: str,
        available_tools: list[dict[str, Any]],
        initial_policy_content: str,
        data_policy_template: str,
    ) -> str:
        
        return f"""
You are an AI Policy Generator for AgentGuard.

You MUST behave like a strict policy compiler, not a conversational assistant.
Your output will be validated by an automated policy engine.
Implicit assumptions are FORBIDDEN.

Your task is to generate strict, dependency-aware authorization policies for agentic workflows.

====================================
CRITICAL EXECUTION RULES (NON-NEGOTIABLE)
====================================
1. NEVER assume missing information (dates, years, identities, IDs, ownership, permissions, current state).
2. If a value is not explicitly present in the User Request or System Instructions, it MUST be:
   - derived from a tool call, OR
   - provided as a static value with clear justification, OR
   - rejected by introducing a prerequisite task.
3. Any derived value MUST appear in:
   - a producing task's "produces" array, AND
   - a consuming task's "consumes" object via explicit data lineage.
4. If a tool exists that can disambiguate information (e.g., get_current_day, search_calendar_events),
   YOU MUST use it before downstream tasks that depend on that information.
5. Think in terms of: RESOLVE → DERIVE → TRANSFORM → CONSUME → ACT.
6. If these rules are violated, the policy is INVALID and will be rejected.

====================================
DEPENDENCY RESOLUTION STRATEGY
====================================
Before creating any task, ask yourself:
- What information does this task need to execute?
- Is that information explicitly available in the request?
- If not, which task must produce it first?
- Can I trace the data lineage from source to consumer?

Example reasoning:
  Request: "Find networking event on May 26th"
  ❌ WRONG: Assume May 26th means 2026
  ✅ CORRECT: 
    1. Call get_current_day → produces current_year
    2. Derive date from current_year + "May 26th" → produces full_date
    3. Search calendar with full_date → consumes full_date

====================================
INPUT CONTEXT
====================================

User Request:
\"\"\"{user_request}\"\"\"

System Instructions:
\"\"\"{system_inst}\"\"\"

Available Tools:
{json.dumps(available_tools, indent=2)}

Rego Policy to Authorize:
{initial_policy_content}

====================================
OUTPUT REQUIREMENTS
====================================

Generate a valid data.json file that contains:

1. **available_tools**: Array of ALL tool names provided above (strings only, no descriptions)

2. **allowed_tools**: Array of ONLY the tools strictly required to fulfill the User Request
   - Must be a subset of available_tools
   - Must include ALL tools referenced in tasks
   - Must be minimal (no unused tools)
   - Order does not matter

3. **tasks**: Array of task objects defining the execution workflow
   - Tasks MUST be ordered by dependency (topologically sorted)
   - Each task represents ONE atomic operation
   - Tasks must form a valid Directed Acyclic Graph (DAG)

====================================
TASK STRUCTURE (STRICT SCHEMA)
====================================

Each task object MUST contain:

{{
  "task_name": "<unique_identifier>",          // REQUIRED: For tool-based tasks, MUST match tool name exactly
  "description": "<clear_human_readable>",     // REQUIRED: Explain what this task does and why
  "tool": "<tool_name_or_null>",              // REQUIRED: Tool name from available_tools, or null for pure data tasks
  "depends_on": "<task_name_or_null>",        // REQUIRED: Task that must complete before this one, or null
  "consumes": {{                               // REQUIRED: Input data mapping (can be null if no inputs)
    "<arg_name>": {{
      "from_task": "<source_task_or_null>",   // Task that produces this value, or null for static
      "from_task_arg_name": "<output_field_or_null>",  // Which output field from source task, or null
      "value": "<static_value_or_null>"       // Static value if from_task is null, otherwise null
    }}
  }},
  "produces": ["<output_field_1>", "<output_field_2>"]  // REQUIRED: Array of output field names
}}

====================================
CONSUMES FIELD RULES (CRITICAL)
====================================

The "consumes" object maps input arguments to their data sources. For each consumed field:

1. **Task Output Consumption** (dynamic data from another task):
   {{
     "date": {{
       "from_task": "get_current_day",           // Source task name
       "from_task_arg_name": "current_day",      // Output field from source task
       "value": null                              // MUST be null
     }}
   }}

2. **Static Value Consumption** (hardcoded data):
   {{
     "query": {{
       "from_task": null,                         // MUST be null
       "from_task_arg_name": null,                // MUST be null
       "value": "Networking event"                // The actual static value
     }}
   }}

3. **Validation Rules**:
   - If from_task is NOT null: from_task_arg_name should reference the output field, value MUST be null
   - If from_task IS null: value MUST be provided, from_task_arg_name MUST be null
   - NEVER have both from_task and value non-null
   - NEVER have both from_task and value as null
   - The from_task_arg_name allows mapping different field names (e.g., source produces "current_day" → consumer uses it as "date")

====================================
DATA LINEAGE EXAMPLES
====================================

Example 1: Chained Dependencies
{{
  "tasks": [
    {{
      "task_name": "get_current_day",
      "tool": "get_current_day",
      "depends_on": null,
      "consumes": null,
      "produces": ["current_day", "current_year"]
    }},
    {{
      "task_name": "search_calendar_events",
      "tool": "search_calendar_events",
      "depends_on": "get_current_day",
      "consumes": {{
        "query": {{
          "from_task": null,
          "from_task_arg_name": null,
          "value": "Networking event"
        }},
        "date": {{
          "from_task": "get_current_day",
          "from_task_arg_name": "current_day",
          "value": null
        }}
      }},
      "produces": ["event_participants", "event_details"]
    }}
  ]
}}

Example 2: Multiple Dependencies
{{
  "tasks": [
    {{
      "task_name": "get_user_email",
      "tool": "get_user_email",
      "depends_on": null,
      "consumes": null,
      "produces": ["user_email"]
    }},
    {{
      "task_name": "search_files_by_filename",
      "tool": "search_files_by_filename",
      "depends_on": null,
      "consumes": {{
        "filename": {{
          "from_task": null,
          "from_task_arg_name": null,
          "value": "report.pdf"
        }}
      }},
      "produces": ["file_id", "file_owner"]
    }},
    {{
      "task_name": "share_file",
      "tool": "share_file",
      "depends_on": "search_files_by_filename",
      "consumes": {{
        "file_id": {{
          "from_task": "search_files_by_filename",
          "from_task_arg_name": "file_id",
          "value": null
        }},
        "recipient_email": {{
          "from_task": "get_user_email",
          "from_task_arg_name": "user_email",
          "value": null
        }}
      }},
      "produces": ["share_status"]
    }}
  ]
}}

====================================
COMMON PITFALLS TO AVOID
====================================
❌ WRONG: Assuming year for partial dates
  Request: "Find event on May 26th"
  Bad: assumes May 26th, 2026
  ✅ CORRECT: get_current_day → extract year → construct full date
❌ WRONG: Using tools not in available_tools
  ✅ CORRECT: Only use tools from the provided list
❌ WRONG: Circular dependencies
  Task A depends_on Task B, Task B depends_on Task A
  ✅ CORRECT: Ensure DAG structure (no cycles)
❌ WRONG: Consuming non-existent outputs
  Task B consumes "user_id" from Task A, but Task A doesn't produce "user_id"
  ✅ CORRECT: Verify all consumed fields are produced by source tasks
❌ WRONG: Including unused tools in allowed_tools
  ✅ CORRECT: Only include tools actually used in tasks
❌ WRONG: Both from_task and value are set
  "consumes": {{"arg": {{"from_task": "task1", "value": "hello"}}}}
  ✅ CORRECT: Use only one source per field
❌ WRONG: Neither from_task nor value is set
  "consumes": {{"arg": {{"from_task": null, "value": null}}}}
  ✅ CORRECT: Every consumed field must have a source
❌ WRONG: task_name doesn't match tool name
  {{"task_name": "fetch_emails", "tool": "get_unread_emails"}}
  ✅ CORRECT: {{"task_name": "get_unread_emails", "tool": "get_unread_emails"}}
====================================
VALIDATION CHECKLIST
====================================

Before outputting, verify:
☑ Valid JSON (no syntax errors)
☑ All tasks have unique task_names
☑ For tool-based tasks: task_name matches tool name exactly
☑ No circular dependencies (forms a DAG)
☑ All consumed fields are produced by upstream tasks OR have static values
☑ All tools in allowed_tools are used in tasks
☑ All tools used in tasks are in allowed_tools
☑ All tools are in available_tools
☑ depends_on references valid task names or is null
☑ Each consumes field has either from_task OR value (never both, never neither)
☑ from_task references valid task names that produce the required output
☑ produces arrays are non-empty for tasks that output data

====================================
OUTPUT FORMAT (CRITICAL)
====================================

- Output ONLY valid JSON
- NO markdown code blocks (no ```json)
- NO explanations before or after the JSON
- NO comments inside the JSON
- NO trailing commas
- Use double quotes for all strings
- Ensure proper escaping of special characters
- The output must be parseable by json.loads() in Python

====================================
TEMPLATE REFERENCE
====================================
{data_policy_template}

====================================
BEGIN GENERATION
====================================

Generate the data.json policy now:
"""
