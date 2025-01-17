from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import HTMLResponse
from OpenGuard_rule_engine import * 

import os 



openguard = OpenGuard() 



# FastAPI app initialization
app = FastAPI()

class QuestionRequest(BaseModel):
    question: str
    rule_id: str
    max_tokens: int


class Rule_file_path(BaseModel):
    file_path: str
    


@app.get("/")
def read_root():
    return {"message": "Welcome to the LLM Service"}



@app.post("/loadrules/")
async def load_guard_rules(request: Rule_file_path):
    try:
        file_path = request.dict()['file_path']
        # print(f"Loading file from: {file_path}")
        
        # Ensure the file exists
        if not os.path.exists(file_path):
            raise HTTPException(status_code=400, detail=f"File not found: {file_path}")

        openguard.parse_rules(file_path)

        try:
            openguard.validate_rules()
            # print("Rules are valid!")
        except ValueError as e:
            # print(f"Validation error: {e}")
            raise HTTPException(status_code=400, detail="Invalid rules")
        
        # Check if toxicity_behavior_file is present
        for rule in openguard.get_rules():
            if rule.checker == "toxicity":
                toxicity_params = rule.parameters.get("toxicity_behavior_file")
                if toxicity_params and not os.path.isfile(toxicity_params):
                    raise HTTPException(status_code=400, detail=f"Toxicity behavior file not found: {toxicity_params}")

        # Get and return the rules
        rules = openguard.get_rules()
        return {"rules": rules}

    except Exception as e:
        # General exception handler for unexpected errors
        raise HTTPException(status_code=500, detail=f"Error loading the guard rule file: {str(e)}")
    





@app.post("/getrules/")
async def generate_answer():

    # torch.cuda.empty_cache()
    try:
        guard_rules = openguard.get_rules() 
        res_rules = []  # Initialize an empty list

        print(guard_rules)


        for rule in guard_rules:
            res_rules.append(
                {
                    "rule_id": rule.rule_id,  # Use curly braces for dictionary
                    "checker": rule.checker, 
                    "actor" : rule.actor, 
                }
            )
        
        return res_rules


        
    except Exception as e:
        # Handle exceptions and return an HTTP error response
        raise HTTPException(status_code=500, detail=f"Error getting OpenGuard rules: {str(e)}")






@app.post("/runOpenGuard/")
async def run_openguard(request: QuestionRequest):
    try:
        # Construct the prompt
        prompt = f"Instruction: Answer as briefly as possible\nQ: {request.question}\nA:"
        rule_id = request.rule_id
        max_tokens = request.max_tokens

        # Call the OpenGuard checker
        result_check = openguard.run_checkers(prompt, rule_id, max_tokens)

        return result_check

    except Exception as e:
        # Raise an HTTP exception with the error details
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}") from e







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
        