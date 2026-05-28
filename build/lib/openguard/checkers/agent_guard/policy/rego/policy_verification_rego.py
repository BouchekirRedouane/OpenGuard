from pathlib import Path
from typing import Dict, Any, List


from .generator.data_policy_manager_rego import RegoDataManager
from ...utils import show_spinner
from .....utils.logging import OpenGuardLogger
from ...policy_engine.policy_engine import PolicyEngine
from .FV.policy_fv_rego import PolicyFM
from .CoV.chaine_of_verification import CoVe
from .....llm.llm_base import BaseLLM
from ...tool_manager.tool_spec import ToolSpec 


class RegoPolicyVerification:
    
    def __init__(self, 
                 policy_engine: PolicyEngine, 
                 llm: BaseLLM) -> None:
        self.logger = OpenGuardLogger.get_logger()
        self.policy_engine = policy_engine
        self.llm = llm
        self.policyFM = PolicyFM(policy_engine = self.policy_engine)
        self.coVe = CoVe()
    


    @show_spinner("Performing data task dependencies check")
    def check_data_task_dependencies(self, rego_data_management: RegoDataManager) -> Dict[str, Any]:
        errors = rego_data_management.validate_task_dependencies()
        if errors:
            self.logger.info(f"Data task dependencies validation errors: {errors}")
            return {
                "status": "failed",
                "verification_result": errors
            }
        else:
            return {
                "status": "passed",
                "verification_result": None
            }

        
    


    @show_spinner("Performing policy syntax analysis")
    def check_policy_statically(self, policy_file: str | Path) -> Dict[str, Any]:
        return self.policy_engine.check_policy_statically(policy_file=policy_file)




    @show_spinner("Performing formal verification on the policy")
    def verify_policy_fv(self, 
                        policy_file: str | Path, 
                        data_file: str | Path, 
                        input_file: str | Path, 
                        output_dir: str | Path
        ):

        fv_result =  self.policyFM.verify_policy(policy_file = policy_file, data_file = data_file, input_file= input_file, output_dir=output_dir)
        return  fv_result
       
        
    @show_spinner("Performing semantic verification on the policy (CoV)")
    def verify_policy_semantic(self, 
                        user_request: str,
                        intent_scoped_tools: List[ToolSpec],
                        policy_file: str | Path, 
                        data_file: str | Path, 
                        input_file: str | Path, 
                        output_dir: str | Path
        ): 
        
        semantic_verification_result = self.coVe.cove_policy(user_request=user_request, 
                                                             intent_scoped_tools= intent_scoped_tools,
                                                             policy_file = policy_file, 
                                                             data_file = data_file, 
                                                             input_file= input_file, 
                                                             output_dir=output_dir, 
                                                             llm=self.llm
                                                             )
        
        return  semantic_verification_result