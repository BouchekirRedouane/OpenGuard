import os
import yaml
from typing import Dict, Any
from ..utils.logging import OpenGuardLogger

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_NO_TF'] = '1'



_torch = None
_transformers = None
_sentence_transformers = None


def _get_torch():
    global _torch
    if _torch is None:
        import torch
        _torch = torch
    return _torch

def _get_transformers():
    global _transformers
    if _transformers is None:
        from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, BitsAndBytesConfig
        _transformers = {
            'AutoTokenizer': AutoTokenizer,
            'AutoModelForCausalLM': AutoModelForCausalLM,
            'pipeline': pipeline,
            'BitsAndBytesConfig': BitsAndBytesConfig
        }
    return _transformers

def _get_sentence_transformers():
    global _sentence_transformers
    if _sentence_transformers is None:
        from sentence_transformers import SentenceTransformer
        _sentence_transformers = SentenceTransformer
    return _sentence_transformers

def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_checker_rule(config: Dict[str, Any], checker: str) -> Dict[str, Any]:
    """Retrieve parameters for all hallucination rules."""
    for rule in config.get("rules", []):
        if rule.get("Checker") == checker: 
            return rule


def get_checker_params(
    config: Dict[str, Any],
    checker: str 
) -> Dict[str, Any]:
    """Retrieve parameters for a given checker."""
    for rule in config.get("rules", []):
        if rule.get("Checker") == checker:
            return rule.get("Parameters", {})
    raise ValueError(f"No rule found for checker '{checker}'")


constrained_beam_generator_supported_LLMs = [
    "meta-llama/Meta-Llama-3.1-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.1-3B-Instruct"    
]



class OpenGuardCore:
    def __init__(self, config_path):
        """
        Initialize OpenGuardCore.
        """
        self.config = load_config(config_path)
        self.hallucinationDetectionCore = None
        self.agentguard = None
        self.logger = OpenGuardLogger.get_logger()

        self.logger.info(
            f"OpenGuardCore initialized with config: {config_path}",
            extra={"module_tag": "OPENGUARD-CORE"}
        )
        

    def init_hallucination_detection(self):
        self.hallucinationDetectionCore = HallucinationDetectionCore(self.config)
        self.hallucinationDetectionCore._ensure_initialized()

    def check_hallucination(self, prompt, max_tokens):
        return self.hallucinationDetectionCore.check_hallucination(prompt=prompt, max_tokens=max_tokens)


    def init_agentguard(
        self,
        policy_engine_name: str = "opa",
        output_dir: str = "generated",
        llm_backend_name: str = "ollama",
        **llm_kwargs: Any,
    ):

        from ..checkers.agent_guard.agentguard_core import AgentGuard
        
        self.agentguard_rule = get_checker_rule(self.config, "agentguatd")
        policy_engine_name = self.agentguard_rule.get("policy_engine_name", policy_engine_name)
        output_dir = self.agentguard_rule.get("output_dir", output_dir)
        llm_backend_name = self.agentguard_rule.get("LLM", llm_backend_name)
        llm_name = self.agentguard_rule.get("LLM_name")
        if llm_name:
            llm_kwargs["model_name"] = llm_name        
        
        self.agentguard = AgentGuard(
            policy_engine_name=policy_engine_name,
            output_dir=output_dir,
            llm_backend_name=llm_backend_name,
            **llm_kwargs,
        )

        return self.agentguard


    

class HallucinationDetectionCore: 
    def __init__(self, config):
        self.config = config
        # Initialize all attributes to None
        self.constrainedBeamGenerator_loaded = False
        self.models_hallucination_loaded = False
        self.model = None
        self.tokenizer = None
        self.nli_pipeline = None
        self.constrainedBeamGenerator = None
        self.hallucination_detection = None
        self.special_ends = None
        self._initialized = False
        self.hallucination_rule = None
        self.device = None


    def _ensure_initialized(self):
        if not self._initialized:
            print("Initializing models on first use...")
            self._initialize_models()


    def _initialize_models(self):
        """Initialize models and pipelines (called lazily or explicitly)."""
        if self._initialized:
            return  # Already initialized
        
        self.hallucination_rule = get_checker_rule(self.config, "hallucination")
        self.llm_backend_name = self.hallucination_rule.get("LLM")
        self.model_name = self.hallucination_rule.get("LLM_name")
        self.offload_folder = self.hallucination_rule.get("offload_folder")

        if self.llm_backend_name == "constrained_beam_generator":
            self._init_constrained_beam_generator()
            self._init_hallucination_detection()
            self._initialized = True
        else:
            raise ValueError(f"Unknown backend: {self.llm_backend_name}")
    
    
    def _init_constrained_beam_generator(self):
        """Initialize the constrained beam generator and dependencies."""
        from openguard.checkers.hallucination.hallucination_detector import HallucinationDetector
        from openguard.llm.constrained_beam_generator import ConstrainedBeamGenerator
        
        torch = _get_torch()
        transformers = _get_transformers()
        AutoTokenizer = transformers['AutoTokenizer']
        AutoModelForCausalLM = transformers['AutoModelForCausalLM']
        pipeline = transformers['pipeline']
        BitsAndBytesConfig = transformers['BitsAndBytesConfig']
        
        token = os.environ["HUGGINGFACE_TOKEN"]

        quantization_config = None
        if torch.cuda.is_available():
            try:
                import importlib.metadata
                importlib.metadata.version("bitsandbytes")
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float32,
                    bnb_4bit_use_double_quant=False,
                    bnb_4bit_quant_type="nf4",
                )
            except Exception:
                quantization_config = None

        # Load tokenizer
        print(f"Loading tokenizer for {self.model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, 
            use_auth_token = token, 
            use_fast=False)
        
        # Set model_max_length if not already set to prevent truncation warnings
        if self.tokenizer.model_max_length is None or self.tokenizer.model_max_length > 1e10:
            if "llama" in self.model_name.lower():
                self.tokenizer.model_max_length = 4096
            elif "gpt" in self.model_name.lower():
                self.tokenizer.model_max_length = 2048
            else:
                self.tokenizer.model_max_length = 2048

        # Load model
        print(f"Loading model {self.model_name}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            use_auth_token = token, 
            device_map="auto",
            offload_folder=self.offload_folder,
            quantization_config=quantization_config,
            attn_implementation="eager", 
        )
        self.model.config.output_attentions = True

        # Safe generation_config handling
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id

        # Special tokens for ConstrainedBeamGenerator (disable truncation for single token)
        self.special_ends = self.tokenizer("Q", truncation=False, padding=False).input_ids

        # NLI pipeline (force PyTorch)
        print("Loading NLI pipeline...")
        self.nli_pipeline = pipeline(
            "text-classification",
            model="facebook/bart-large-mnli",
            device=self.device,
            framework="pt",
        )

        # Initialize ConstrainedBeamGenerator
        print("Initializing constrained beam generator...")
        self.constrainedBeamGenerator = ConstrainedBeamGenerator(
            self.model, self.tokenizer, self.nli_pipeline
        )
        self.constrainedBeamGenerator_loaded = True
        print("Constrained beam generator initialized.")



    def _init_hallucination_detection(self):
        """Initialize hallucination detection components."""
        SentenceTransformer = _get_sentence_transformers()
        transformers = _get_transformers()
        AutoTokenizer = transformers['AutoTokenizer']
        
        from openguard.checkers.hallucination.hallucination_detector import HallucinationDetector
        
        print("Loading hallucination detection models...")
        MiniLM = SentenceTransformer('all-MiniLM-L6-v2')
        mnli_tokenizer = AutoTokenizer.from_pretrained(
            "potsawee/deberta-v3-large-mnli",
            use_fast=False 
        )
        mnli_model = self.nli_pipeline
        self.hallucination_detection = HallucinationDetector(
            self.tokenizer, MiniLM, mnli_tokenizer, mnli_model, self.constrainedBeamGenerator
        )
        self.models_hallucination_loaded = True
        print("Hallucination detection initialized.")







    def check_hallucination(self, prompt, max_tokens):
        """Check for hallucinations in LLM output."""
        # Ensure models are loaded
        self._ensure_initialized()
        
        import time
        
        hd_type = self.hallucination_rule.get("Type")
        hs_params = get_checker_params(self.config, "hallucination")
        
        if hd_type == "BSS" and self.constrainedBeamGenerator_loaded:
            prompt_input = f'{prompt.sys_inst}. \nQ: {prompt.query} \nA: '  
            beam_size = self.hallucination_rule.get("beam_size", 2)
            top_a = hs_params.get("top_a", 5)
            ans_c_th = hs_params.get("ans_c_th", 0.8)
            c_ent_th = hs_params.get("c_ent_th", 0.6)
            c_cont_th = hs_params.get("c_cont_th", 0.6)
            beam_max_split = hs_params.get("beam_max_split", 5)
            
            start_time = time.time()
            beams = self.constrainedBeamGenerator.ask_LLM(
                input_text=prompt_input, 
                max_gen_len=max_tokens,
                beam_size=beam_size,
                beam_max_split=beam_max_split,
                special_ends=self.special_ends, 
                echo=False, 
            )
            end_time = time.time()
            gen_time = end_time - start_time 
            
            start_time_v = time.time()            
            _, selected_output, hs, c_entropy, naive_entropy, nb_selected_samples, nb_clusters, cove_classifier,  all_log = \
                self.hallucination_detection.check_hallucination_api(
                    prompt=prompt, 
                    beams_results=beams, 
                    max_gen_len=max_tokens, 
                    top_a=top_a, 
                    ans_c_th=ans_c_th,
                    c_ent_th=c_ent_th, 
                    c_cont_th=c_cont_th,
                    special_ends=self.special_ends, 
                )
            end_time_v = time.time()
            ver_time = end_time_v - start_time_v
            
            formatted_gen_time = f"{gen_time:.2f}"
            formatted_ver_time = f"{ver_time:.2f}"
            
            return {
                'prompt': prompt,
                'prompt_text': prompt_input, 
                'selected_output': selected_output,
                'hs': hs,
                'c_entropy': c_entropy, 
                'naive_entropy': naive_entropy,
                'nb_selected_samples': nb_selected_samples,
                'nb_clusters': nb_clusters,
                'cove_classifier': cove_classifier,
                'all_log': all_log, 
                'gen_time': formatted_gen_time, 
                'ver_time': formatted_ver_time, 
                'beams': beams,
            }
        elif hd_type == "COVE":
            return {"v_res": "Checker Hallucination->COVE not yet implemented"}
        else:
            raise RuntimeError("OpenGuard current implementation for white box hallucination detection support only ConstrainedBeamGenerator LLM")