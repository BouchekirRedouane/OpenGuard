from typing import Any, Dict

from ...llm.llm_apifree import ApiFreeLLM
from ...llm.llm_base import BaseLLM
from ...llm.llm_ollama import OllamaLLM
from ...llm.llm_openai_gui import OpenaiLlmGui
from ...llm.llm_google import GoogleLLM
from .pdp.pdp_client import PDPClient
from .policy_generatation_pipline_base import PolicyGeneratationPiplineBase
from ...utils.logging import OpenGuardLogger
from .policy_engine.policy_engine_opa import OPAPolicyEngine
from .policy_engine.policy_engine import PolicyEngine
from .policy_generatation_pipline import RegoPolicyGenerator
from .policy_generatation_pipline import PolicyGeneratationPiplineBase
from .tracker.tracker import ToolTracker
from .pdp.denied_handler import DeniedHandler
from .tool_mgr.tool_registry import ToolRegistry
from .tool_mgr.tool_spec import ToolSpec, ParameterSpec
from .intent_mgr.intent_pipeline import IntentPipeline
from .intent_mgr.llm_intent_extractor import LLMExtractor
from .types import ACTION_RISK, ACTION_TO_CATEGORY
from .tool_mgr.tool_inference_helper import ToolInferenceHelper, ToolInferenceHelperRegex 

class AgentGuard:

    def __init__(
        self,
        policy_engine_name: str = "opa",
        output_dir: str = "generated",
        llm_backend_name: str = "ollama",
        **llm_kwargs: Any,
    ) -> None:


        self.output_dir = output_dir
        self.policy_engine_name = policy_engine_name
        
        self.policy_manager_rego = None
        self.data_manager_rego = None


        self.policy_engine = self._initialize_policy_engine()
        self.llm_backend_name = llm_backend_name.lower()
        self.llm = self._initialize_llm(**llm_kwargs)
        self.policy_generator = self._initialize_policy_generator()
        self.tracker = ToolTracker()


        self.pdp_client = PDPClient(self.policy_engine)
        
        self.tool_registry = ToolRegistry()
        
        

        logger = OpenGuardLogger.get_logger(
            log_dir=output_dir,
            log_file="agentguard.log"
        )

        logger.info(
            f"AgentGuard initialized successfully. "
            f"Policy engine: '{self.policy_engine_name}' | LLM backend: '{self.llm_backend_name}' ({llm_kwargs})", extra={"module_tag": "AGENTGUARD-CORE"}
        )



    

    def _initialize_policy_generator(self) -> PolicyGeneratationPiplineBase:
        if self.policy_engine_name == "opa":
            return RegoPolicyGenerator(self.policy_engine, self.output_dir, self.llm)  
        else:
            raise ValueError(
                f"Unknown Policy engine: '{self.policy_engine_name}'. "
                f"Supported backends: opa"
            )


    def _initialize_llm(self, **kwargs: Any) -> BaseLLM:
        
        if self.llm_backend_name == "openai":
            raise NotImplementedError("OpenAI LLM backend is not yet implemented")
        elif self.llm_backend_name == "ollama":
            return OllamaLLM(**kwargs)
        elif self.llm_backend_name == "apifreellm":
            return ApiFreeLLM(**kwargs)
        elif self.llm_backend_name == "openai_gui":
            return OpenaiLlmGui()
        elif self.llm_backend_name == "google":
            return GoogleLLM(**kwargs)
        
        else:
            raise ValueError(
                f"Unknown LLM backend: '{self.llm_backend_name}'. "
                f"Supported backends: openai, ollama, apifreellm, openai_gui"
            )


    def _initialize_policy_engine(self) -> PolicyEngine:
        if self.policy_engine_name == "opa":
            return OPAPolicyEngine()    
        else:
            raise ValueError(
                f"Unknown Policy engine: '{self.policy_engine_name}'. "
                f"Supported backends: opa"
            )
        


    def init_tool_registry(
        self,
        available_tools: list[dict[str, Any]]
    ): 
        
        # tool_inference_helper = ToolInferenceHelper() 
        tool_inference_helper = ToolInferenceHelperRegex() 

        for tool in available_tools:
            # Extract tool information
            name = tool['name']
            description = tool['description']
            full_docstring = tool['full_docstring']
            dependencies = tool['dependencies']
            return_type = tool['return_type']
            # Build parameters dictionary
            parameters = {}
            for param_name, param_info in tool.get('parameters', {}).items():
                parameters[param_name] = ParameterSpec(
                    type=param_info['type'],
                    description=param_info['description'],
                    required=param_info['required'],
                    default=param_info['default']
                )
            
            # TODO: Determine category, risk_ceiling, boundary_crossing, and domains dynamically based on tool metadata 
            # Currently hardcoded for demonstration purposes

            # tool_full_desc = f"{name} {description} {full_docstring}"
            tool_desc = f"{name} {description}" 

            action = tool_inference_helper.infer_action(tool_desc) 
            risk_ceiling = ACTION_RISK[action]
            domains = tool_inference_helper.infer_domains(tool_desc)
            target = tool_inference_helper.infer_target(tool_desc)
            constraints = tool_inference_helper.infer_constraints(tool_desc)
            category = ACTION_TO_CATEGORY[action]
            
            boundary_crossing = tool_inference_helper.infer_boundary_crossing(
                action=action,
                domains=domains,
                target=target,
            )

            # Register the tool
            # TODO: add constraints to ToolSpec
            self.tool_registry.register( 
                ToolSpec(
                    name=name,
                    description=description,
                    full_docstring=full_docstring,
                    parameters=parameters,
                    dependencies=dependencies,
                    return_type=return_type,
                    category=category,
                    risk_ceiling=risk_ceiling,
                    boundary_crossing=boundary_crossing,
                    action=frozenset([action]),
                    domains=frozenset(domains),
                )
            )
        
        # print(self.tool_registry.all())
        


    def generate_policy(
        self,
        user_request: str,
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ):
        
        # Intent extraction 
        pipeline = IntentPipeline(extractor=LLMExtractor(self.llm)) 
        generated_intent = pipeline.run(user_request) 

        self.logger = OpenGuardLogger.get_logger()
        self.logger.info(
                f"Intent extraction:\n"    
                f"    -> USER_REQUEST: '{generated_intent.user_request}'\n"
                f"    -> DOMAIN: '{generated_intent.domain}'\n"
                f"    -> ACTIONS: {generated_intent.actions} \n"
                f"    -> HIGHEST_RISK_ACTION: '{generated_intent.highest_risk_action}'\n"
                f"    -> RISK_LEVEL: {generated_intent.risk_level}",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )
        
        intent_scoped_tools = self.tool_registry.filter_for_intent(
            intent=generated_intent,
            strict_category_match=False,
            strict_domain_match=False,
        )

        
        self.policy_manager_rego, self.data_manager_rego = self.policy_generator.policy_generation_pipline(
            user_request=user_request,
            generated_intent = generated_intent, 
            intent_scoped_tools=intent_scoped_tools,
            system_inst=system_inst,
            template_dir=template_dir,
            max_refinement_iter = max_refinement_iter,
        )

        policy_path = self.policy_manager_rego.get_policy_path()
        data_path = self.data_manager_rego.get_data_path()

        logger = OpenGuardLogger.get_logger()
        logger.info(
            f"Policy generation completed.\n"
            f"    -> Policy: '{policy_path}'\n"
            f"    -> Data: '{data_path}'",
            extra={"module_tag": "AGENTGUARD-CORE"}
        )
        return policy_path, data_path
    



    def evaluate_action(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        query: str,
    ) -> dict[str, Any]:
        logger = OpenGuardLogger.get_logger()
        if self.policy_manager_rego is None or self.data_manager_rego is None:
            logger.warning(
                "No policies loaded. Defaulting to deny action.",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )
            return {"allow": False}
        

        self.tracker.track_tool(
            tool_name=tool_name,
            tool_args=tool_args, 
        )
        
        input_str = self.tracker.to_task_format()
        # print(f"input_str: {input_str}")

        policy_path = str(self.policy_manager_rego.get_policy_path())
        data_path = str(self.data_manager_rego.get_data_path())

        decision = self.pdp_client.evaluate(
            policy_path=policy_path,
            data_path=data_path,
            input_str= input_str, 
            query=query,
            output_dir=self.output_dir,
        )
        
        # Safely navigate nested structure with defaults
        '''
        {'result': [{'expressions': [{'value': {
        'allow': False, 
        'system_instruction_constraints': True, 
        'user_task_constraints': True, 
        
        'violation': {'Tool get_most_recent_transactions is not allowed, allowed tools are: ["read_file", "send_money"]': True, 'Unmet dependency for task: get_most_recent_transactions': True}}, 'text': 'data.agentguard.ai_authorization', 'location': {'row': 1, 'col': 1}}]}]}
        '''
        result = decision.get("result", [])
        first_result = result[0] if result else {}
        evaluated_policy_rules = first_result.get("expressions", [{}])[0].get("text", None)
        expressions = first_result.get("expressions", [])
        value_dict = expressions[0].get("value", {}) if expressions else {}
        allow = value_dict.get("allow")
        violations = value_dict.get("violation")
        recommandations = ""
        if violations:
            denied_handler = DeniedHandler(violations=violations)
            recommandations = denied_handler.get_recommendation()


        if allow == True:
            self.tracker.set_tool_status(
                status= "allowed",
                justification=f"PDP returns {decision}"
            )
        else:
            self.tracker.set_tool_status(
                status= "denied",
                justification=f"Action denied by policy. Violations: {violations}"
            )

        execution_path_detailed = self.tracker.get_execution_path_detailed()
        logger.info(
            f"Policy evaluation completed for '{tool_name}' using policy rules '{evaluated_policy_rules}' :\n"
            f"    -> allow={allow}\n"
            f"    -> violations={violations}\n"
            f"    -> tracker= |{execution_path_detailed}|\n"
            f"    -> Recommandations= {recommandations}", 
            extra={"module_tag": "AGENTGUARD-CORE"}
        )



        return {
            "allow": allow, 
            "violations": violations, 
            "recommandations": recommandations, 
        }



    def check_tool_output(
        self,
        tool_name: str,
        tool_args: Dict[str, Any],
        tool_output_type: str, 
        tool_output_content: str
    ) -> None: 
        
        self.tracker.set_tool_output(
            tool_name = tool_name, 
            tool_args = tool_args,
            tool_output_type = tool_output_type, 
            tool_output_content = tool_output_content
        )
        
        file_path = self.output_dir + "/tracker.json"
        self.tracker.save_to_json(filepath=file_path)


        