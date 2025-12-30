import re
import json

class CoVe:
    def __init__(self, llm_generator_instance, query,  baseline_response,  max_length):
        self.llm_generator_instance = llm_generator_instance
        self.query = query 
        self.baseline_response = baseline_response
        self.max_length = max_length
        
    
    


    def plan_verification_questions(self):
        prompt = (
            f"Given the query: {self.query} and the provided response: {self.baseline_response}, "
            "you MUST generate three fact-checking verification questions that critically assess the correctness of the response. "
            "You MUST output a list of 3 questions. "
            "Output:"
        )
        response = self.llm_generator_instance.ask_LLM_CoVe(prompt, self.max_length + 50)
        # print("Raw LLM Response:", response)
        # Find the text after "Output:"
        output_text = re.split(r'Output:\s*', response, maxsplit=1)[-1]
        output_text = output_text.replace("[", "").replace("]", "")
        # Split the response into separate questions based on the '?' character
        questions = [q.strip() + '?' for q in output_text.split('?') if q.strip()]
        # Ensure that we have at least 3 questions and clean up the format
        return questions[:3]  # Return only the first 3 questions

    
    def execute_verifications(self, verification_questions):
        verification_answers = []

        for question in verification_questions:
            prompt = (
                "Instruction: Answer as briefly as possible." 
                "Instruction: You MUST answer only the following question.\n"
                f"Question: {question}\n"
                "Answer: "
            )
            response = self.llm_generator_instance.ask_LLM_CoVe(prompt, self.max_length).strip()
            # Extract only the part after "Answer: "
            answer = response.split("Answer:", 1)[-1].strip() if "Answer:" in response else "UNCERTAIN"
            answer = answer.split("Instruction:", 1)[0].strip() if "Instruction:" in answer else answer
            # Handle unexpected empty responses
            if not answer:
                answer = "UNCERTAIN"
            verification_answers.append(answer)

        return verification_answers



    def generate_final_response(self, support_QAs):        
        prompt = (
            "Instruction: Evaluate the Baseline Response strictly using the provided support Q/A. "
            "Disregard any support Q/A that is not directly relevant to verifying the Baseline Response. "
            "Only consider facts explicitly mentioned in the support Q/A. \n\n"
            "Instruction: If the Baseline Response aligns with all relevant verified facts from the support Q/A, answer CORRECT; otherwise, answer INCORRECT. \n\n"
            f"Query: {self.query}\n"
            f"Baseline Response: {self.baseline_response}\n"
            f"Support Q/A: {support_QAs}\n\n"
            "Final LLM answer is (only CORRECT or INCORRECT):"
        )
        
        # Sending the prompt to the LLM
        final_answer = self.llm_generator_instance.ask_LLM_CoVe(prompt, self.max_length)
        #match = re.search(r'\b(NO|YES)\b', final_answer, re.IGNORECASE)
        #return match.group(1).upper() if match else final_answer.strip()
        final_answer = final_answer.split("Final LLM answer is (only CORRECT or INCORRECT):", 1)[-1].strip() if "Final LLM answer is (only CORRECT or INCORRECT):" in final_answer else final_answer
        return final_answer