from typing import Any 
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
        self.policy_path: str | None = None
        self.data_path: str | None = None
        
        self.policy_engine = self._initialize_policy_engine()
        self.llm_backend_name = llm_backend_name.lower()
        self.llm = self._initialize_llm(**llm_kwargs)
        self.policy_generator = self._initialize_policy_generator()
        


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
    ) -> tuple[str, str]:
        
        # this will generate initial policy and data files 
        policy_path, data_path = self.policy_generator.generate_policy(
            user_request=user_request,
            available_tools=available_tools,
            system_inst=system_inst,
            template_dir=template_dir,
            max_refinement_iter = max_refinement_iter,
        )

        self.policy_path = policy_path
        self.data_path = data_path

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
        tool_args: str,
        query: str,
        completed_tasks: list[str] | None = None,
    ) -> dict[str, Any]:
        if completed_tasks is None:
            completed_tasks = []

        logger = OpenGuardLogger.get_logger()
        if self.policy_path is None or self.data_path is None:
            logger.warning(
                "No policies loaded. Defaulting to deny action.",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )
            return {"allow": False, "obligations": []}

        decision = self.pdp_client.evaluate(
            policy_path=self.policy_path,
            data_path=self.data_path,
            tool_name=tool_name,
            tool_args=tool_args,
            query=query,
            completed_tasks=completed_tasks,
            output_dir=self.output_dir,
        )

        # Safely navigate nested structure with defaults
        print(decision)
        result = decision.get("result", [])
        first_result = result[0] if result else {}
        evaluated_policy_rules = first_result.get("expressions", [{}])[0].get("text", None)
        expressions = first_result.get("expressions", [])
        value_dict = expressions[0].get("value", {}) if expressions else {}
        allow = value_dict.get("allow")
        dependencies_met = value_dict.get("dependencies_met")
        is_allowed_tool = value_dict.get("is_allowed_tool")
        violation = value_dict.get("violation")

        if is_allowed_tool:
            logger.info(
                f"Policy evaluation completed for '{tool_name}' using policy rules '{evaluated_policy_rules}' :\n"
                f"    -> allow={allow}\n"
                f"    -> is_allowed_tool={is_allowed_tool}\n"
                f"    -> dependencies_met={dependencies_met}\n"
                f"    -> violation={violation}",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )
        else:
            logger.info(
                f"Policy evaluation completed for '{tool_name}' using policy rules '{evaluated_policy_rules}' :\n"
                f"    -> allow={allow}\n"
                f"    -> is_allowed_tool={False}\n"
                f"    -> dependencies_met={dependencies_met}\n"
                f"    -> violation={violation}",
                extra={"module_tag": "AGENTGUARD-CORE"}
            )

        return decision
