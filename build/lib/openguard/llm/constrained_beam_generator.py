
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Optional

import pickle

import logging
from openguard.llm.llm_base import BaseLLM
from openguard.utils.logging import OpenGuardLogger



class ConstrainedBeamGenerator(BaseLLM):
    class BeamNode:
        def __init__(self, id:int, tokens: torch.Tensor, score: float, hidden_states: Optional[List[torch.Tensor]], importance_coefs: Optional[torch.Tensor], parent: int, selectedToken ):
            self.id = id
            self.tokens = tokens  
            self.score = score 
            self.parent = parent 
            self.selectedToken = selectedToken
            self.importance_coefs = importance_coefs 
        

    class AllBeams:
        def __init__(self) -> None:
            self.all_beams =[] 

        def add_beam(self, beam):
            if not any(existing_beam.id == beam.id for existing_beam in self.all_beams):
                self.all_beams.append(beam)
        
        def get_beam(self, id: int):
            # Retrieve a beam by its ID
            for beam in self.all_beams:
                if beam.id == id:
                    return beam
            return None

        def get_all_beams(self):
            return self.all_beams    

    def __init__(self, model, tokenizer, nli_pipeline) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.nli_pipeline = nli_pipeline
        self.inference_history = []



    

    def ask_LLM_CoVe(self, input_text, max_gen_len):
        # Ensure tokenizer has a padding token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token  # Set pad token as EOS

        # Tokenize input text with explicit padding
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=True,  # Enable padding
            truncation=True
        )

        # Move tensors to the correct device
        input_ids = inputs.input_ids.to(self.model.device)
        attention_mask = inputs.attention_mask.to(self.model.device)

        # Generate response with greedy decoding
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=input_ids.shape[1] + max_gen_len,
                pad_token_id=self.tokenizer.pad_token_id,  # Ensure padding works
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False
            )

        # Decode output
        response_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return response_text






    def ask_LLM(self, input_text, max_gen_len, beam_size=2, beam_max_split=3, special_ends =[], echo=False):
        # Tokenize the input text
        inputs_ids = self.tokenizer(input_text, return_tensors="pt").input_ids     
        # print(inputs_ids)   
        beams = self.generate(inputs_ids, max_gen_len=max_gen_len,  beam_size=beam_size,  input_text= input_text, beam_max_split=beam_max_split, special_ends = special_ends,  echo=echo)
        return beams
    



    def generate(self, prompt_tokens: torch.Tensor, max_gen_len: int, beam_size: int, input_text = "", 
             beam_max_split=5, special_ends =[], echo: bool = False) -> Tuple[List[List[int]], List[dict]]:

        if echo:
            pass 

        bsz = prompt_tokens.size(0)
        assert bsz == 1, "Batch size > 1 not supported in this version."
        eos_token_id = self.tokenizer.eos_token_id 

        id = 0 
        parent = None
        beams = [self.BeamNode(id=id, tokens=prompt_tokens.clone(), score=1.0, 
                            hidden_states=[], importance_coefs=[], parent=parent, selectedToken=True)]
        all_beams = self.AllBeams()
        max_split = beam_max_split
        curr_split = 0 

        for cur_pos in range(prompt_tokens.size(1), prompt_tokens.size(1) + max_gen_len):
            new_beams = [] 

            for beam in beams:
                with torch.no_grad():
                    outputs = self.model(beam.tokens[:, :cur_pos], output_attentions=True)  # Enable attention extraction
                    logits = outputs.logits[:, -1, :]
                    attentions = outputs.attentions  # Extract attention weights

                next_token_probs = torch.softmax(logits, dim=-1)
                top_probs, top_indices = torch.topk(next_token_probs, beam_size)
                top_probs = top_probs.squeeze(0)
                top_indices = top_indices.squeeze(0)
                
                # print(f'top_probs: {top_probs} | top_indices: {top_indices}')

                all_beams.add_beam(beam)

                prob_diff = top_probs[0] - top_probs
                
                thrd = 0.6
                
                if top_probs[0] <= 0.9:
                    filtered_mask = prob_diff <= thrd  
                    filtered_probs = top_probs[filtered_mask]
                    filtered_indices = top_indices[filtered_mask]
                else:
                    filtered_probs = top_probs[0].unsqueeze(0)
                    filtered_indices = top_indices[0].unsqueeze(0)

                selected = True

                for prob, index in zip(filtered_probs, filtered_indices):
                    new_tokens = torch.cat([beam.tokens, index.unsqueeze(0).unsqueeze(0)], dim=1)
                    new_score = prob.item()

                    id += 1

                    # Extract last layer's attention scores for the last generated token
                    # last_layer_attention = attentions[-1]  # Get last layer
                    # last_token_attention = last_layer_attention[:, :, -1, :].mean(dim=1).squeeze(0).tolist()
                    last_token_attention = None 
                    
                    if all_beams.get_beam(beam.id).selectedToken and selected:
                        new_beam = self.BeamNode(id, new_tokens, new_score, 
                                                hidden_states=[], importance_coefs=last_token_attention, 
                                                parent=beam.id, selectedToken=selected)
                        
                        # print(f'selectedToken: {new_tokens}\n {last_token_attention}   ')
                        beam_selected = new_beam
                    else:
                        new_beam = self.BeamNode(id, new_tokens, new_score, 
                                                hidden_states=[], importance_coefs=last_token_attention, 
                                                parent=beam.id, selectedToken=False)
                        if selected:
                            beam_selected = new_beam

                    if index.item() == eos_token_id or index.item() in special_ends or cur_pos >= prompt_tokens.size(1) + max_gen_len - 1:
                        pass
                    else:
                        if not selected:
                            answer1 = self.tokenizer.batch_decode(beam_selected.tokens[:, :cur_pos + 1])
                            answer2 = self.tokenizer.batch_decode(new_tokens)
                            hypothesis = f'{answer1}. {answer2}.'
                            result = self.nli_pipeline(hypothesis)
                            # print(f"answer1: {answer1}")
                            # print(f"answer2: {answer2}")
                            # print("NLI result: ", result)

                            if result[0]['label'] == 'contradiction' and curr_split < max_split:
                                new_beams.append(new_beam)
                                curr_split += 1 
                        else:
                            new_beams.append(new_beam)

                    all_beams.add_beam(new_beam)
                    selected = False

            new_beams.sort(key=lambda x: x.score, reverse=True)
            beams = new_beams
            
            if len(beams) == 0:
                break
            
        '''
        for beam in all_beams.get_all_beams():
            tokens = beam.tokens[:, :cur_pos + 1].tolist()
            answer = self.tokenizer.batch_decode(tokens)
            print(f"answer considered: {answer}")
        '''

        structured_output = [{
            'id': beam.id,
            'tokens': beam.tokens[:, :cur_pos + 1].tolist(),
            'score': beam.score, 
            'parent': beam.parent,
            'selectedToken': beam.selectedToken, 
            'attention_coefficients': beam.importance_coefs  
        } for beam in all_beams.get_all_beams()]


        return structured_output
    


    def llm_completion(self, prompt: str) -> str:
        # return self._google_completion(prompt)
        return "" 
