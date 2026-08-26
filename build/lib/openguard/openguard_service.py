from fastapi import FastAPI, HTTPException, UploadFile, File 
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
import os, shutil
import yaml
from fastapi.middleware.cors import CORSMiddleware

from openguard.core.openguard_core import OpenGuardCore



import os 


app = FastAPI()

origins = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://192.168.17.20:3000",
    "*"  
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Prompt(BaseModel):
    sys_inst: str
    query: str



class QuestionRequest(BaseModel):
    prompt: Prompt
    rule_id: str
    LLM : str
    max_tokens: int



class LLM_name(BaseModel):
    LLM: str
    


class Prompt:
    def __init__(self, sys_inst, query):
        self.sys_inst = sys_inst
        self.query = query

class HallucinationConfig(BaseModel):
    llm_backend: str
    llm_name: str
    beam_size: int
    beam_max_split: int
    top_a: int
    ans_c_th: float
    c_ent_th: float
    c_cont_th: float
    system_instruction: str
    max_tokens: int



max_tokens = 50
config_path = "./openguard/core/config.yaml"

global openGuardCore 
openGuardCore = OpenGuardCore(config_path) 

global hallucination_initialized 
hallucination_initialized = False





@app.get("/")
def read_root():
    return {"message": "Welcome to OpenGuard"}


@app.get("/getHallucinationConfig/")
async def get_hallucination_config():
    try:
        with open(config_path, "r") as f:
            config_data = yaml.safe_load(f)
        return config_data
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to read config: {str(e)}")
    
    

@app.post("/initHallucinationDetection/")
async def init_hallucination_detection(config: HallucinationConfig):
    global openGuardCore
    global hallucination_initialized

    try:
        # Load existing config.yaml or create default
        if os.path.exists(config_path):
            with open(config_path, "r") as f:
                yaml_config = yaml.safe_load(f)
        else:
            yaml_config = {"rules": []}

        # Update or overwrite the BSS rule
        yaml_config["rules"] = [
            {
                "rule_ID": "1",
                "Actor": "system",
                "Checker": "hallucination",
                "Type": "BSS",
                "LLM": config.llm_backend,
                "LLM_name": config.llm_name,
                "offload_folder": "./offload_folder",
                "Parameters": {
                    "beam_size": config.beam_size,
                    "beam_max_split": config.beam_max_split,
                    "top_a": config.top_a,
                    "ans_c_th": config.ans_c_th,
                    "c_ent_th": config.c_ent_th,
                    "c_cont_th": config.c_cont_th
                },
                "Event": "OnHallucinationDetection",
                "Action": "FilteringAction"
            }
        ]

        # Save YAML
        with open(config_path, "w") as f:
            yaml.safe_dump(yaml_config, f)

        # Re-initialize OpenGuardCore
        from openguard.core.openguard_core import OpenGuardCore
        openGuardCore = OpenGuardCore(config_path)
        openGuardCore.init_hallucination_detection()
        hallucination_initialized = True

        return {"message": "OpenGuard initialized successfully with new configuration"}

    except Exception as e:
        print(e)
        raise HTTPException(status_code=500, detail=f"Error initializing OpenGuard: {str(e)}")



@app.post("/runOpenGuard_hd/")
async def run_openguard(request: QuestionRequest):
    try:    
        global openGuardCore 
        global hallucination_initialized
        if hallucination_initialized == False:            
            init_hallucination_detection()

        print("Running hallucination check...")
        # Create a test prompt
        prompt = Prompt(
            sys_inst= request.prompt.sys_inst, 
            query= request.prompt.query
        )




        result = openGuardCore.check_hallucination(prompt, max_tokens)

        # Display results
        # print("\n=== RESULTS ===")
        # print(f"Prompt: {result['prompt_text']}")
        # print(f"Selected Output: {result['selected_output']}")
        # print(f"Hallucination Score: {result['hs']}")
        # print(f"Cluster Entropy: {result['c_entropy']}")
        # print(f"Naive Entropy: {result['naive_entropy']}")
        # print(f"Number of Selected Samples: {result['nb_selected_samples']}")
        # print(f"Number of Clusters: {result['nb_clusters']}")
        # print(f"Generation Time: {result['gen_time']} seconds")
        # print(f"Verification Time: {result['ver_time']} seconds")
        # print(f"\nAll Logs: {result['all_log']}")

        return result

    except Exception as e:
        # Raise an HTTP exception with the error details
        print(e)
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}") from e

      