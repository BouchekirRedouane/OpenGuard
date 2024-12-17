from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import pickle
from fastapi.responses import HTMLResponse


from Hallucination_Detection.utils import *
from Hallucination_Detection.llama_Generator import *
from Hallucination_Detection.HallucinationDetection import *

import torch

# Initialize the model, tokenizer, and pipeline
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3.1-8B")
model.generation_config.pad_token_id = tokenizer.pad_token_id

device = 0 # cpu
nli_pipeline = pipeline("text-classification", model="facebook/bart-large-mnli", device=device)


# Define your llama generator instance
llama_generator_instance = llama_Generator(model, tokenizer, nli_pipeline)


hallucination_detection = HallucinationChecker()



# FastAPI app initialization
app = FastAPI()

class QuestionRequest(BaseModel):
    question: str
    


@app.get("/")
def read_root():
    return {"message": "Welcome to the LLM Service"}


@app.post("/generate/")
async def generate_answer(request: QuestionRequest):

    # torch.cuda.empty_cache()
    try:
        # Prepare the input data
        prompt = 'Instruction: Answer as briefly as possible \nQ: ' + str(request.dict()['question'] ) + '\nA:' 
        
        # Generate the output using your generator
        beams = llama_generator_instance.ask_llama3(
            input_text = prompt, 
            max_gen_len=50,
            token_selection_strategy = 'greedy', 
            beam_size = 2,
            echo=False, 
        )
        
        # print(beams)

        _, selected_output, ans_prob, nb_selected_samples, nb_clusters, all_log = \
                    hallucination_detection.check_hallucination_api(prompt=prompt, beams_results=beams)



        # Return the result
        return {
            'prompt': prompt,
            'selected_output': selected_output,
            'ans_prob': ans_prob,
            'nb_selected_samples': nb_selected_samples,
            'nb_clusters': nb_clusters,
            'all_log': all_log, 
        }

    except Exception as e:
        # Handle exceptions and return an HTTP error response
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")


@app.post("/beamstree/")
async def display_beams_tree():
    try:
        with open('/home/faghih/Desktop/Llama3_1/OpenGuard_outputs/Beams_result.pkl', 'rb') as f:
            loaded_results = pickle.load(f)
            beams = loaded_results[0]['Beams']
        
        html_content = show_decisiom_tree(beams=beams, tokenizer=tokenizer, return_html=True)
        html_file_path = "/home/faghih/Desktop/Llama3_1/OpenGuard_outputs/Beam_search_tree.html"
        with open(html_file_path, "r", encoding="utf-8") as file:
            html_content = file.read()
        return HTMLResponse(content=html_content, status_code=200)
    
    except Exception as e:
        return {"error": str(e)}
        