from typing import Any, Dict 
from ...llm.llm_apifree import ApiFreeLLM
from ...llm.llm_base import BaseLLM
from ...llm.llm_ollama import OllamaLLM
from ...llm.llm_openai_gui import OpenaiLlmGui
from ...llm.llm_google import GoogleLLM

from .pdp.pdp_client import PDPClient
from .policy.policy_generator_base import PolicyGeneratorBase
from ...utils.logging import OpenGuardLogger
from .policy_engine.policy_engine_opa import OPAPolicyEngine
from .policy_engine.policy_engine import PolicyEngine
from .policy.rego.policy_generator_rego import RegoPolicyGenerator
from .policy.policy_generator_base import PolicyGeneratorBase
from .policy.rego.generator.policy_manager_rego import PolicyRegoManager
from .policy.rego.generator.data_policy_manager_rego import RegoDataManager
from .pdp.tracker import ToolTracker
from .pdp.denied_handler import DeniedHandler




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
   
        
        logger = OpenGuardLogger.get_logger(
            log_dir=output_dir,
            log_file="agentguard.log"
        )

        logger.info(
            f"AgentGuard initialized successfully. "
            f"Policy engine: '{self.policy_engine_name}' | LLM backend: '{self.llm_backend_name}' ({llm_kwargs})", extra={"module_tag": "AGENTGUARD-CORE"}
        )



    

    def _initialize_policy_generator(self) -> PolicyGeneratorBase:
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


    def generate_policy(
        self,
        user_request: str,
        available_tools: list[dict[str, Any]],
        system_inst: str,
        template_dir: str,
        max_refinement_iter: int = 3,
    ):
        
        
        self.policy_manager_rego, self.data_manager_rego = self.policy_generator.generate_policy(
            user_request=user_request,
            available_tools=available_tools,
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


        