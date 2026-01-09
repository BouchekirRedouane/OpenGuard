import subprocess
import json
from pathlib import Path
from typing import Dict, Any
from ...utils import show_spinner

from .....utils.logging import OpenGuardLogger
from ...policy_engine.policy_engine import PolicyEngine
from .FV.policy_fv_rego import PolicyFM

class RegoPolicyVerification:
    
    def __init__(self, policy_engine: PolicyEngine) -> None:
        self.logger = OpenGuardLogger.get_logger()
        self.policy_engine = policy_engine
        self.policyFM = PolicyFM(policy_engine = self.policy_engine)
    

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
       
        
