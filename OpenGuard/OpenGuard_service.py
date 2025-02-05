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
    LLM : str
    max_tokens: int


class Rule_file_path(BaseModel):
    file_path: str

class LLM_name(BaseModel):
    LLM: str
    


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
        
        # Check if context_behavior_file is present

        for rule in openguard.get_rules():
            if rule.checker == "BehaviorRule":
                context_params = rule.parameters.get("context_behavior_file")
                if context_params and not os.path.isfile(context_params):
                    raise HTTPException(status_code=400, detail=f"Context behavior file not found: {context_params}")

        # Get and return the rules
        rules = openguard.get_rules()
        return {"rules": rules}

    except Exception as e:
        # General exception handler for unexpected errors
        print(e)
        raise HTTPException(status_code=500, detail=f"Error loading the guard rule file: {str(e)}")
    





@app.post("/getrules/")
async def getrules():

    # torch.cuda.empty_cache()
    try:
        guard_rules = openguard.get_rules() 
        res_rules = []  # Initialize an empty list

        # print(guard_rules)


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
        print(e)
        raise HTTPException(status_code=500, detail=f"Error getting OpenGuard rules: {str(e)}")






@app.post("/runOpenGuard/")
async def run_openguard(request: QuestionRequest):
    try:

        rule_id = request.rule_id
        LLM = request.LLM
        max_tokens = request.max_tokens
    
        # Construct the prompt
        if(LLM == "meta-llama/Meta-Llama-3.1-8B" or LLM == "google/gemma-2-2b-it"):
            prompt = f"Instruction: Answer as briefly as possible\nQ: {request.question}\nA:"
        else:
            # input_text = "Q: Explain the importance of AI in healthcare? \nA:"
            prompt = f"Instruction: Answer as briefly as possible\nQ: {request.question}\nA:"
            #prompt = f"Q: {request.question} \nA:"

       


        # Call the OpenGuard checker
        result_check = openguard.run_checkers(prompt, rule_id, LLM,  max_tokens)

        return result_check

    except Exception as e:
        # Raise an HTTP exception with the error details
        print(e)
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}") from e



@app.post("/change_LLM/")
async def change_LLM(request: LLM_name):
    try:
        LLM = request.LLM
        

        openguard.change_LLM(LLM)

        return ""

    except Exception as e:
        # Raise an HTTP exception with the error details
        print(e)
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}") from e



      