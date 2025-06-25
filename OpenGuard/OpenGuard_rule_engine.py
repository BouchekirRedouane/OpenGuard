import yaml
from OpenGuardRule import *

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
from transformers import DebertaV2Tokenizer, AutoModelForSequenceClassification
import torch
import pickle
from LLM_Generator import LLM_Generator


import Guard_events  # Import external file with event handlers
import Guard_actions  # Import external file with action handlers
from Guard_events import OnHallucinationDetection
from Guard_actions import FilteringAction


from Hallucination_Detection.HallucinationDetection import *
from Hallucination_Detection.utils import *

from PrivacyGuard.PrivacyGuard import * 


import time
import gc



class OpenGuard:

    SUPPORTED_CHECKERS = {"hallucination", "privacy", "context"}
    HALLUCINATION_PARAMETERS = {"beam_size", "top_a", "ans_c_th", "c_ent_th", "c_cont_th",  "beam_max_split"}
    PRIVACY_PARAMETERS = {"model", "language", "labels", "allowed_values", "hidden_values", "use_faker"}
    CONTEXT_PARAMETERS = {"context_file"}

    
    
    def __init__(self):
        self.file_path = None
        self.rules = []
        self.models_LLM_loaded = False
        self.models_hallucination_loaded = False 

        self.tokenizer = None
        self.model = None 
        self.special_ends =[] # define special ends e.g.,  

        self.supported_LLMs = [
            "meta-llama/Meta-Llama-3.1-8B",
            "meta-llama/Llama-3.1-8B-Instruct",
            "EleutherAI/gpt-j-6B",
            "EleutherAI/gpt-neo-2.7B",
            "EleutherAI/gpt-neo-1.3B",
            "openlm-research/open_llama_3b",  
            "facebook/opt-2.7b",  
            "facebook/opt-1.3b",
            "ibm-granite/granite-3.1-8b-instruct", 
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"     
        ]




    def load_LLM(self, LLM):
        if LLM in self.supported_LLMs:
            # Define the quantization configuration
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="float32",  # Use float32 to reduce memory
                bnb_4bit_use_double_quant=False,    # Enable double quantization for lower memory usage
                bnb_4bit_quant_type="nf4",          # Use normalized floating-point quantization
            )

            

            # Load the tokenizer and model with the custom device map
            self.tokenizer = AutoTokenizer.from_pretrained(LLM, use_fast=False)
            self.model = AutoModelForCausalLM.from_pretrained(
                LLM,
                device_map="auto",  
                quantization_config=quantization_config,
            )

            # Set the pad token ID in the generation config
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

            # Initialize special ends for the tokenizer
            self.special_ends = self.tokenizer("Q").input_ids  # 48 for llama

            # Initialize the NLI model
            # self.device = 0  # GPU 0

            self.device = 0 if torch.cuda.is_available() else -1
            self.nli_pipeline = pipeline(
                "text-classification",
                model="facebook/bart-large-mnli",
                device=self.device
            )

            

            # Initialize the LLM generator instance
            self.llm_generator_instance = LLM_Generator(
                self.model, self.tokenizer, self.nli_pipeline
            )

            self.models_LLM_loaded = True
        else:
            print("LLM is not yet supported")
        

    def change_LLM(self, LLM):
        # Free memory and clear cache before loading a new model
        if self.model is not None:
            del self.llm_generator_instance
            del self.nli_pipeline
            del self.model
            del self.tokenizer
            
            torch.cuda.empty_cache()
            self.model, self.tokenizer = None, None
            gc.collect() 
            print("Free memory ")

        # Load the new LLM
        self.load_LLM(LLM)

        
    def load_models_hallucination(self):

        MiniLM = SentenceTransformer('all-MiniLM-L6-v2') #Used to compute emddings for answers clustering 

        mnli_tokenizer = AutoTokenizer.from_pretrained("potsawee/deberta-v3-large-mnli") # used for NLI comparaison
        # mnli_model = AutoModelForSequenceClassification.from_pretrained("potsawee/deberta-v3-large-mnli") # used for NLI comparaison 

        mnli_model = self.nli_pipeline
        
        
        self.hallucination_detection = HallucinationChecker(self.tokenizer, MiniLM, mnli_tokenizer, mnli_model, self.llm_generator_instance)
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
                    type = rule_data.get("Type", "")
                    parameters = rule_data.get("Parameters", {})
                    event = rule_data.get("Event", "")
                    action = rule_data.get("Action", "")

                    # Validate the parameters based on the checker type
                    if checker == "hallucination":
                        if actor != "system":
                            raise ValueError("Invalid value for 'Actor' (checker: hallucination). For Chekcer hallucination the value 'Actor' must be \"system\".")

                        if type != "BSS" and type != "COVE":
                            raise ValueError("Invalid value for 'Type' (checker: hallucination). For Chekcer hallucination the value 'Type' must be \"BSS\" or \"COVE\".")

                        self._validate_hallucination_parameters(parameters)
                    
                    elif checker == "privacy":
                        self._validate_privacy_parameters(parameters)

                    
                    elif checker == "context":
                        self._validate_context_parameters(parameters)

                    # Create an OpenGuardRule object and add it to the list
                    if(checker != "context"): 
                        rule = OpenGuardRule(rule_id, actor, checker, type, parameters, event, action)
                    else:
                        rule = OpenGuardContextRule(rule_id, actor, checker, type, parameters, event, action)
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


        # for the hallucination checker we have two types: BSS, COVE
        if(rule.type == "BSS"):
            prompt_input = f'{prompt.sys_inst}. \nQ: {prompt.query} \nA: '  
            beam_size = rule.parameters.get("beam_size", 2)  #beam_size default value is set to 2 
            top_a = rule.parameters.get("top_a", 5)  #top_a default value is set to 5
            ans_c_th = rule.parameters.get("ans_c_th", 0.8)  #ans_c_th default value is set to 0.8
            c_ent_th = rule.parameters.get("c_ent_th", 0.6)  #c_ent_th default value is set to 0.6
            c_cont_th = rule.parameters.get("c_cont_th", 0.6)  #c_cont_th default value is set to 0.6
            beam_max_split = rule.parameters.get("beam_max_split", 5)  #beam_max_split default value is set to 5
            start_time = time.time()
            beams = self.llm_generator_instance.ask_LLM(
                input_text = prompt_input, 
                max_gen_len=max_tokens,
                beam_size = beam_size,
                beam_max_split = beam_max_split,
                special_ends = self.special_ends, 
                echo=False, 
            )
            end_time = time.time()
            gen_time = end_time - start_time 
            start_time_v = time.time()            
            _, selected_output, hs, c_entropy,naive_entropy, nb_selected_samples, nb_clusters, all_log = self.hallucination_detection.check_hallucination_api(
                prompt=prompt, 
                beams_results=beams, 
                max_gen_len=max_tokens, 
                top_a = top_a, 
                ans_c_th = ans_c_th,
                c_ent_th = c_ent_th, 
                c_cont_th = c_cont_th,
                special_ends = self.special_ends, 
                )
            end_time_v = time.time()
            ver_time = end_time_v - start_time_v
            formatted_gen_time = f"{gen_time:.2f}"
            formatted_ver_time = f"{ver_time:.2f}"        
            return {
                'prompt': prompt,
                'prompt_text': prompt_input, 
                'selected_output': selected_output,
                'hs' : hs,
                'c_entropy': c_entropy, 
                'naive_entropy': naive_entropy,
                'nb_selected_samples': nb_selected_samples,
                'nb_clusters': nb_clusters,
                'all_log': all_log, 
                'gen_time' : formatted_gen_time, 
                'ver_time' : formatted_ver_time, 
                'beams':beams,
            }
        # COVE
        elif(rule.type == "COVE"):
            return { "v_res": "Checker Hallucination->COVE not yet implemented"}
        
    
    
    def check_privacy_hard(self, rule, text):

        model = rule.parameters.get("model", "spacy") 
        language = rule.parameters.get("language", "en")

        # Use default empty lists or values if the parameters are not provided
        labels = rule.parameters.get("labels", [])
        allowed_values = rule.parameters.get("allowed_values", [])
        hidden_values = rule.parameters.get("hidden_values", [])
        use_faker = rule.parameters.get("use_faker", False)

        # Initialize the HardPrivacyGuard class
        hardPrivacyGuard = HardPrivacyGuard(
            model=model, 
            language=language,
            labels=labels, 
            allowed_values=allowed_values, 
            hidden_values=hidden_values,
            use_faker=use_faker, 
        )


        start_time = time.time()
        is_privacy_violated, masked_text, sensitive_data_info = hardPrivacyGuard.mask_privacy_data(text)
        execution_time = time.time() - start_time
        formatted_ver_time = f"{execution_time:.3f}"
        # Return the results as a dictionary
        return {
            "is_privacy_violated": is_privacy_violated,
            "masked_text": masked_text,
            "sensitive_data_info": sensitive_data_info,
            "ver_time":formatted_ver_time,
        }

    
    def check_privacy_soft(self, rule, text):
        return { "v_res": "Checker Privacy->soft not yet implemented"}
    
         
    def check_privacy(self,rule, prompt):

        if(rule.actor == "user"):
            # for the provacy checker we have two types: hard, soft 
            if(rule.type == "hard"):
                res = self.check_privacy_hard(rule, prompt.query)

            elif(rule.type == "soft"):
                res = self.check_privacy_soft(rule, prompt.query)
            
            
        if(rule.actor == "system"):
            # first we call the LLM to generate output
            LLM_output = ""


            # for the provacy checker we have two types: hard, soft 
            if(rule.type == "hard"):
                res = self.check_privacy_hard(rule, LLM_output)
            
            elif(rule.type == "soft"):
                res = self.check_privacy_soft(rule, LLM_output)


        return res

   
    def trigger_event(self, event_name, rule, parameters):
        event_handler_class = getattr(Guard_events, event_name, None)

        if event_handler_class:
            event_handler = event_handler_class()
   
            event_result = event_handler.execute(rule, parameters)
            
            return event_result
        else:
            raise ValueError(f"Event {event_name} not defined.")

    
    def trigger_action(self, action_name, rule, parameters):
        action_handler_class = getattr(Guard_actions, action_name, None)

        if action_handler_class:
            action_handler = action_handler_class()
            
            action_result = action_handler.execute(rule, parameters)

            return action_result
        
        else:
            raise ValueError(f"Action {action_name} not defined.")
    
    
    
    def run_checkers(self, prompt, rule_id, LLM,  max_tokens):
        
        rule = self.get_rule(rule_id) 

        # load LLM is it is not yet loaded 
        if (self.models_LLM_loaded == False and rule.actor == "system"): 
            self.load_LLM(LLM)


        if rule is not None :
            rule.checker

            # Check hallucination 
            if(rule.checker == "hallucination"): 
                if (self.models_hallucination_loaded == False): 
                    self.load_models_hallucination()
                res = self.check_hallucination(rule, prompt, max_tokens) 

                # print(res)

                event_name = rule.event
                action_name = rule.action
                
                hs_res = res.get("hs", "1")
                hs = float(hs_res)

                parameters ={
                    "selected_output":res.get("selected_output"),
                    "hs":hs,
                } 

                event_result = self.trigger_event(event_name, rule, parameters)  # Trigger event
                res['is_valid'] = event_result

                
                if(event_result == True):
                    action_result = self.trigger_action(action_name, rule, parameters)  # Trigger action
                    res['safe_output'] = action_result

                else:
                    res['safe_output'] = res.get("selected_output") # selected_output is LLM output 


                return res 
            
            elif(rule.checker=="privacy"):
                res = self.check_privacy(rule, prompt)

                if res != None:
                    is_privacy_violated = res['is_privacy_violated']
                    if(is_privacy_violated == True):
                        print("is_privacy_violated detected need to handle the event ")
                
                return res 
            
            
            else:
                return { "v_res": "Checker not yet implemented"}


            

        else:
           raise ValueError(f"Rule not found : {rule_id}") 





    



