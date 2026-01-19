from pathlib import Path
import json


from ......utils.logging import OpenGuardLogger
from ....policy_engine.policy_engine import PolicyEngine
from .policy_specification_rego import RegoSpecificationASP



_properties = """
% --- Generic allow ---
allow_for(X) :- allow, data_allowed_tools(X).


% --- Gap detection ---
% gap(X) :- data_allowed_tools(X), not allow_for(X).

% --- Conflicting rules ---
deny_for(X) :- data_allowed_tools(X), not allow_for(X).
conflict(X) :- allow_for(X), deny_for(X).

% --- Redundancy rules ---
rule(r0). rule(r1).
triggered_by(r0, "get_current_day").
triggered_by(r1, "search_calendar_events").

allow_by_rule(Rule,X) :- rule(Rule), triggered_by(Rule,X), allow_for(X).

exists_other_rule_allows(R1,X) :-
    rule(R1),
    allow_by_rule(R2,X),
    R1 != R2.

redundant_rule(Rule) :-
    rule(Rule),
    allow_by_rule(Rule,X),
    exists_other_rule_allows(Rule,X).

% #show gap/1.
#show conflict/1.
#show redundant_rule/1.
"""


class PolicyFM:


    def __init__(self, policy_engine: PolicyEngine) -> None:
        self.policy_engine = policy_engine
        self.regoSpecificationASP = RegoSpecificationASP(self.policy_engine)
    

    def verify_policy(self, 
                      policy_file: str | Path, 
                      data_file: str | Path, 
                      input_file: str | Path, 
                      output_dir: str | Path,
        ):

        logger = OpenGuardLogger.get_logger()

        if not Path(policy_file).exists():
            logger.error(
                f"\nPolicy file not found: {policy_file}",
                extra={"module_tag": "AGENTGUARD-PolicyFM"}
            )
            return {
                    "status": "failed",
                    "is_asp_generated": False,
                    "raison": f"Policy file not found: {policy_file}"
            } 

        # TODO update input file to be more accurate for the verification 
        with open(data_file, "r") as f:
            data = json.load(f)
        # Take only the first allowed tool
        output = {"tool": data["allowed_tools"][0]}
        
        input_file = Path(output_dir) / "input.json"
        with open(input_file, "w") as f:
            json.dump(output, f, indent=2)

        # First we generate ASP program for the policy (policy.rego, data.json and input.json)
        asp_file_path, final_asp = self.regoSpecificationASP.translate_to_asp(
            policy_files = [policy_file],
            data_files = [data_file],
            input_files = [input_file],
            output_dir = output_dir ,
        )

        if asp_file_path is not None and final_asp is not None:
            verification_result = self.policy_engine.execute_asp_program(
                asp_program=final_asp, 
                properties=_properties
            )

            if verification_result != None:
                if verification_result['sat'] == False :
                    return {
                            "status": "passed",
                            "is_verification_done": True, 
                            "verification_result": verification_result,
                            "asp_file_path": asp_file_path,
                    } 
                 
                else:
                    return {
                            "status": "failed",
                            "is_verification_done": True, 
                            "verification_result": verification_result,
                            "asp_file_path": asp_file_path,
                    }

            else:
               return {
                    "status": "failed",
                    "is_verification_done": False, 
                    "verification_result": f"Failed to verify asp program ({asp_file_path})",
                    "asp_file_path": asp_file_path,
                }  
        
        else:
            return {
                    "status": "failed",
                    "is_verification_done": False, 
                    "verification_result": "Failed to generate asp program"
            } 



        





