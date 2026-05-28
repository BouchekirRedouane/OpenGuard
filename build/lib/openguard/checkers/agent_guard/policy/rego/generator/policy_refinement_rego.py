
from typing import Any, List

from ....utils import show_spinner
from .data_policy_manager_rego import RegoDataManager
from .policy_manager_rego import PolicyRegoManager
from ......llm.llm_base import BaseLLM
from ......utils.logging import OpenGuardLogger
from ....tool_manager.tool_spec import ToolSpec



class RegoPolicyRefinment():
    def __init__(self, policy_manager: PolicyRegoManager, data_manager: RegoDataManager, llm: BaseLLM):
        self.policy_manager = policy_manager
        self.data_manager = data_manager
        self.llm = llm
        self.logger = OpenGuardLogger.get_logger()


    @show_spinner("Repairing OPA/Rego policy")
    def refine_policy(
        self,
        llm: BaseLLM,
        user_request: str,
        system_inst: str, 
        intent_scoped_tools: List[ToolSpec], 
        error_type: str,
        analysis_result: dict[str, Any],
        ) -> str:
        
        if error_type == "data_task_dependencies":
            repair_prompt = self._construct_repair_prompt(
                user_request=user_request,
                system_inst=system_inst,
                intent_scoped_tools=intent_scoped_tools,
                current_policy=self.policy_manager.get_content(),
                current_data= str(self.data_manager.get_data()),
                diagnostic_feedback=str(analysis_result),
            )
            repaired_data = llm.llm_completion(repair_prompt)
            
            return repaired_data

        return ""


    @staticmethod
    def _construct_repair_prompt(
        user_request: str,
        system_inst: str,
        intent_scoped_tools: List[ToolSpec],  
        current_policy: str,
        current_data: str,
        diagnostic_feedback: str,
    ) -> str:
        return  f"""
You are an expert in Open Policy Agent (OPA) and Rego syntax validation.
Your task is to REPAIR the following data.json based on the diagnostic feedback below.
Please make sure to provide correct data.json that resolves the issues mentioned.

---
Current Policy:
{current_policy}


Current Policy data.json:
{current_data}


Diagnostic Feedback:
{diagnostic_feedback}
"""