import yaml
from OpenGuardRule import *


import Guard_events  # Import external file with event handlers
import Guard_actions  # Import external file with action handlers
from Guard_events import OnHallucinationDetection
from Guard_actions import FilteringAction




from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import pickle
from Hallucination_Detection.utils import *
from Hallucination_Detection.llama_Generator import *
from Hallucination_Detection.HallucinationDetection import *

import time




class OpenGuard:

    SUPPORTED_CHECKERS = {"hallucination", "privacy", "context"}
    HALLUCINATION_PARAMETERS = {"beam_size", "top_a", "ans_c_th", "c_ent_th", "c_cont_th",  "beam_max_split"}
    PRIVACY_PARAMETERS = {"labels", "allowed_values", "hidden_values", "use_faker"}
    CONTEXT_PARAMETERS = {"context_file"}

    
    
    def __init__(self):
        self.file_path = None
        self.rules = []
        self.models_hallucination_loaded = False 

        


    def load_models_hallucination(self):
        # Initialize the model, tokenizer, and pipeline
        self.tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
        self.model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

        # Init NLI model 
        self.device = 0 # cpu
        self.nli_pipeline = pipeline("text-classification", model="facebook/bart-large-mnli", device=self.device)


        # Define your LLM (here llama) generator instance
        self.llama_generator_instance = llama_Generator(self.model, self.tokenizer, self.nli_pipeline)


        # Init the HallucinationChecker 
        self.hallucination_detection = HallucinationChecker()

        self.models_hallucination_loaded = True 



    
    def parse_rules(self, file_path):
        """
        Parses the YAML file and populates the rules list with structured rule objects.
        """
        self.file_path = file_path
        self.rules = []

        try:
            with open(self.file_path, 'r') as file:
                data = yaml.safe_load(file)
                for rule_data in data.get("rules", []):
                    rule_id = rule_data.get("rule_ID", "")
                    actor = rule_data.get("Actor", "")
                    checker = rule_data.get("Checker", "")
                    parameters = rule_data.get("Parameters", {})
                    event = rule_data.get("Event", "")
                    action = rule_data.get("Action", "")

                    # Validate the parameters based on the checker type
                    if checker == "hallucination":
                        self._validate_hallucination_parameters(parameters)
                    elif checker == "privacy":
                        self._validate_privacy_parameters(parameters)
                    elif checker == "context":
                        self._validate_context_parameters(parameters)

                    # Create an OpenGuardRule object and add it to the list
                    if(checker != "context"): 
                        rule = OpenGuardRule(rule_id, actor, checker, parameters, event, action)
                    else:
                        rule = OpenGuardContextRule(rule_id, actor, checker, parameters, event, action)
                    self.rules.append(rule)
                
            

        except Exception as e:
            raise ValueError(f"Error parsing YAML file: {e}")
        


    def _validate_hallucination_parameters(self, parameters):
        for key in parameters:
            if key not in self.HALLUCINATION_PARAMETERS:
                raise ValueError(f"Invalid hallucination parameter: {key}")
        


    def _validate_privacy_parameters(self, parameters):
        for key in parameters:
            if key not in self.PRIVACY_PARAMETERS:
                raise ValueError(f"Invalid privacy parameter: {key}")
        if "use_faker" in parameters:
            if not isinstance(parameters["use_faker"], bool):
                raise ValueError("Invalid value for 'use_faker'. Must be True or False.")

    
    
    def _validate_context_parameters(self, parameters):
        for key in parameters:
            if key not in self.CONTEXT_PARAMETERS:
                raise ValueError(f"Invalid context parameter: {key}")
        if "context_file" not in parameters:
            raise ValueError("Missing required parameter 'context_file' for context checker.")

    
    
    def validate_rules(self):
        """
        Validates the rules in the YAML file to ensure they are well-defined.
        """
        if not self.rules:
            raise ValueError("No rules found. Did you parse the file?")

        for rule in self.rules:
            if not (rule.rule_id and rule.actor and rule.checker and rule.event and rule.action):
                raise ValueError(f"Invalid rule detected: {rule}")
            if rule.checker not in self.SUPPORTED_CHECKERS:
                raise ValueError(f"Unsupported checker type: {rule.checker}")

    
    
    def get_rules(self):
        return self.rules



    def get_rule(self, rule_id): 
        
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        return None  


    def check_hallucination(self,rule, prompt, max_tokens):

        beam_size = rule.parameters.get("beam_size", 2)  #beam_size default value is set to 2 
        top_a = rule.parameters.get("top_a", 5)  #top_a default value is set to 5
        ans_c_th = rule.parameters.get("ans_c_th", 0.8)  #ans_c_th default value is set to 0.8
        c_ent_th = rule.parameters.get("c_ent_th", 0.6)  #c_ent_th default value is set to 0.6
        c_cont_th = rule.parameters.get("c_cont_th", 0.6)  #c_cont_th default value is set to 0.6
        beam_max_split = rule.parameters.get("beam_max_split", 5)  #beam_max_split default value is set to 5

        

        start_time = time.time()
        beams = self.llama_generator_instance.ask_llama3(
            input_text = prompt, 
            max_gen_len=max_tokens,
            token_selection_strategy = 'greedy', 
            beam_size = beam_size,
            beam_max_split = beam_max_split,
            echo=False, 
        )
        end_time = time.time()

        gen_time = end_time - start_time 


        start_time_v = time.time()
        _, selected_output, ans_prob, nb_selected_samples, nb_clusters, all_log = self.hallucination_detection.check_hallucination_api(
            prompt=prompt, 
            beams_results=beams, 
            max_gen_len=max_tokens, 
            top_a = top_a, 
            ans_c_th = ans_c_th,
            c_ent_th = c_ent_th, 
            c_cont_th = c_cont_th
            )
        end_time_v = time.time()

        ver_time = end_time_v - start_time_v


        formatted_gen_time = f"{gen_time:.2f}"
        formatted_ver_time = f"{ver_time:.2f}"
        


        # Return the result
        return {
            'prompt': prompt,
            'selected_output': selected_output,
            'ans_prob': ans_prob,
            'nb_selected_samples': nb_selected_samples,
            'nb_clusters': nb_clusters,
            'all_log': all_log, 
            'gen_time' : formatted_gen_time, 
            'ver_time' : formatted_ver_time
        }


    # Function to trigger the event
    def trigger_event(self, event_name, rule, parameters):
        # Dynamically call the event handler class
        event_handler_class = getattr(Guard_events, event_name, None)

        if event_handler_class:
            # Instantiate the event handler
            event_handler = event_handler_class()
            
            # Execute event
            event_result = event_handler.execute(rule, parameters)
            
            return event_result
        else:
            raise ValueError(f"Event {event_name} not defined.")

    
    # Function to trigger the action
    def trigger_action(self, action_name, rule, parameters):
        # Dynamically call the action handler class
        action_handler_class = getattr(Guard_actions, action_name, None)

        if action_handler_class:
            # Instantiate the action handler
            action_handler = action_handler_class()
            
            # Execute action
            action_result = action_handler.execute(rule, parameters)

            return action_result
        
        else:
            raise ValueError(f"Action {action_name} not defined.")
    
    
    
    def run_checkers(self, prompt, rule_id, max_tokens):
        
        rule = self.get_rule(rule_id) 

        if rule is not None :
            rule.checker

            # Check hallucination 
            if(rule.checker == "hallucination"): 
                if (self.models_hallucination_loaded == False): 
                    self.load_models_hallucination()
                res = self.check_hallucination(rule, prompt, max_tokens) 

                event_name = rule.event
                action_name = rule.action
                ans_prob = res.get("ans_prob", "0")
                hs = 1 - float(ans_prob)  
                parameters ={
                    "hs":hs
                } 

                event_result = self.trigger_event(event_name, rule, parameters)  # Trigger event
                res['is_valid'] = event_result

                if(event_result == True):
                    action_result = self.trigger_action(action_name, rule, parameters)  # Trigger action
                    res['safe_output'] = action_result

                else:
                    res['safe_output'] = res.get("selected_output") # selected_output is LLM output 


                return res 
            
            elif(rule.checker=="context"):
                return { "v_res": "Checker not yet implemented"} 
            
            
            else:
                return { "v_res": "Checker not yet implemented"}


            

        else:
           raise ValueError(f"Rule not found : {rule_id}") 





    



