from transformers import AutoTokenizer, LlamaForCausalLM, pipeline
import torch
import torch.nn.functional as F
import numpy as np

import pickle


from typing import Tuple, List, Optional

class llama_Generator:
    
    class BeamNode:
        def __init__(self, id:int, tokens: torch.Tensor, score: float, hidden_states: Optional[List[torch.Tensor]], importance_coefs: Optional[torch.Tensor], parent: int, selectedToken ):
            self.id = id
            self.tokens = tokens  
            self.score = score 
            self.hidden_states = hidden_states  
            self.importance_coefs = importance_coefs  
            self.parent = parent 
            self.selectedToken = selectedToken 

        def set_hidden_states(self, hidden_states):
            self.hidden_states = hidden_states

        def set_importance_coefs(self, importance_coefs):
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



    def ask_llama3(self, input_text, max_gen_len, token_selection_strategy, temperature=None, beam_size=5, beam_max_split=5, echo=False):
        # Tokenize the input text
        inputs = self.tokenizer(input_text, return_tensors="pt").input_ids
        # print(f'Input size: {inputs.shape} ')

        # Generate output tokens and retrieve the structured output for beams
        beams = self.generate(inputs, max_gen_len=max_gen_len,  beam_size=beam_size, token_selection_strategy=token_selection_strategy,  temperature=temperature,  echo=echo, input_text= input_text, beam_max_split=beam_max_split)

        return beams
    



    def compute_attention_importance(self, attentions, special_token_index=None, prompt_length=None):
        # Assuming the shape of the attention matrix is (batch, heads, seq, seq)
        batch, heads, seq, _ = attentions[0].shape
        assert batch == 1, "Only batch = 1 is supported!"

        # Initialize a tensor to accumulate attention values across heads and layers
        cumulative_attention = torch.zeros(seq).to(attentions[0].device)

        # Iterate over each layer
        for layer_attn in attentions:
            # Accumulate attention across all heads
            layer_attention_sum = torch.zeros(seq).to(layer_attn.device)

            for head in range(heads):
                head_attention = layer_attn[0, head, :, :]  # Shape: (seq, seq)

                # Sum attention for each token in the sequence (aggregate attention received by each token)
                head_attention_sum = head_attention.sum(dim=0)  # Shape: (seq,)

                # Mask prompt tokens if provided
                if prompt_length is not None:
                    head_attention_sum[:prompt_length] = 0  # Set prompt tokens' importance to 0

                # Mask special token if provided
                if special_token_index is not None:
                    head_attention_sum[special_token_index] = 0  # Set special token's importance to 0

                # Accumulate attention across heads
                layer_attention_sum += head_attention_sum

            # Average attention across heads to balance the contribution of each head
            layer_attention_sum /= heads

            # Add this layer's head-averaged attention to the cumulative attention
            cumulative_attention += layer_attention_sum

        # Average across layers
        cumulative_attention /= len(attentions)

        # Apply softmax to normalize cumulative importance scores between 0 and 1
        importance_scores = F.softmax(cumulative_attention, dim=0)

        # Return importance as a numpy array for further use
        return importance_scores.cpu().detach().numpy()






    def compute_similarity_weighted(self, hidden_states1: torch.Tensor, hidden_states2: torch.Tensor) -> float:
        """
        Compute a weighted cosine similarity across all layers between two hidden states tensors.
        Assumes hidden_states1 and hidden_states2 are tensors of shape (layers, seq, embeddings).
        Uses higher weights for later layers.
        """
        num_layers = len(hidden_states1)
        layer_similarities = []

        # Apply a weight that increases for later layers
        weights = torch.linspace(0.1, 1.0, steps=num_layers)

        for i, (layer1, layer2) in enumerate(zip(hidden_states1, hidden_states2)):
            last_token1 = layer1[-1, :].squeeze()  
            last_token2 = layer2[-1, :].squeeze()

            if last_token1.ndim > 1 or last_token2.ndim > 1:
                last_token1 = last_token1.view(-1)
                last_token2 = last_token2.view(-1)

            layer_similarity = F.cosine_similarity(last_token1, last_token2, dim=0).item()
            weighted_similarity = layer_similarity * weights[i].item()  # Apply the weight for this layer
            layer_similarities.append(weighted_similarity)

        # Compute weighted average similarity
        overall_similarity = sum(layer_similarities) / weights.sum().item()
        return overall_similarity




    def generate(self, prompt_tokens: torch.Tensor, max_gen_len: int, beam_size: int, token_selection_strategy: str, temperature: float = 1.0, echo: bool = False, input_text = "", beam_max_split=5) -> Tuple[List[List[int]], List[dict]]:
        if echo:
            # print('Starting generation...')
            pass 

        # Initialization
        max_batch_size: int = 32
        bsz = prompt_tokens.size(0)
        assert bsz <= max_batch_size, f"Batch size {bsz} exceeds maximum allowed {max_batch_size}."

        pad_id = self.tokenizer.pad_token_id 
        eos_token_id = self.tokenizer.eos_token_id

        # Prepare initial beam
        id = 0 
        parent = None

        beams = [self.BeamNode(id = id, tokens=prompt_tokens.clone(), score=1.0, hidden_states=[], importance_coefs=[], parent = parent, selectedToken=True)]
        
        all_beams = self.AllBeams()


        max_split = beam_max_split
        curr_split = 0 


        for cur_pos in range(prompt_tokens.size(1), prompt_tokens.size(1) + max_gen_len):
            new_beams = []  # To hold new beams

            # Process each beam
            for beam in beams:
                with torch.no_grad():
                    if echo:
                        current_beam_text = self.tokenizer.batch_decode(beam.tokens[:, :cur_pos + 1])
                        # print(f'\nID:{id} {current_beam_text}   (size: {beam.tokens[:, :cur_pos + 1].shape})')


                    outputs = self.model(beam.tokens[:, :cur_pos], output_attentions=True, output_hidden_states=True)
                    logits = outputs.logits[:, -1, :]  # Get the logits for the last generated token

                    # Save attention maps and hidden states for the current beam
                    # importance_coefs =  self.compute_attention_importance(outputs.attentions, prompt_length=len(prompt_tokens)) 
                    importance_coefs =[] 
                    beam.set_importance_coefs(torch.tensor(np.array(importance_coefs)))

                    



                # Token selection
                next_token_probs = torch.softmax(logits, dim=-1)  # Compute probabilities
                top_probs, top_indices = torch.topk(next_token_probs, beam_size)  # Get top-k tokens

                top_probs = top_probs.squeeze(0)
                top_indices = top_indices.squeeze(0)
                
                

                # beam.set_hidden_states([])

                '''
                if top_indices[0].item == eos_token_id or top_indices[0].item() == 48  or cur_pos >= prompt_tokens.size(1) + max_gen_len - 1 :  
                    # set hidden states for the beam 
                    beam.set_hidden_states(outputs.hidden_states)
                else: 
                    beam.set_hidden_states([])
                '''
                
                
                
                all_beams.add_beam(beam)


                # Calculate the difference of each probability from the top probability (top_probs[0])
                prob_diff = top_probs[0] - top_probs

                # Filter to keep only the probabilities where prob_diff <= thrd
                thrd = 0.4
                
                if top_probs[0] <= 0.8:
                    filtered_mask = prob_diff <= thrd  
                    filtered_probs = top_probs[filtered_mask]
                    filtered_indices = top_indices[filtered_mask]
                
                else:
                    filtered_probs = top_probs[0].unsqueeze(0)
                    filtered_indices = top_indices[0].unsqueeze(0)
                    
                
                
                
                selected = True
                

                for prob, index in zip(filtered_probs,filtered_indices):

                    new_tokens = torch.cat([beam.tokens, index.unsqueeze(0).unsqueeze(0)], dim=1)  # Append the new token to the sequence
                    # new_score = beam.score * prob.item()  



                    new_score = prob.item()  
                    
                    # Create a new node for the new beam

                    id = id + 1
                    if all_beams.get_beam(beam.id).selectedToken and selected:
                        new_beam = self.BeamNode(id, new_tokens, new_score,[] , [], parent=beam.id, selectedToken = selected)
                        beam_selected = new_beam
                    else:
                        new_beam = self.BeamNode(id, new_tokens, new_score,[] , [], parent=beam.id, selectedToken = False)
                        if selected: 
                             beam_selected = new_beam

  
                    if index.item() == eos_token_id or index.item() == 48 or cur_pos >= prompt_tokens.size(1) + max_gen_len - 1 :  
                        # print(f"Reaching eos_token_id for id: {id}  and item: {index.item()}")
                        new_beam.set_hidden_states(outputs.hidden_states)

                    else:
                        if not selected: 
                            answer1 = self.tokenizer.batch_decode(beam_selected.tokens[:, :cur_pos + 1])
                            answer2 = self.tokenizer.batch_decode(new_tokens)
                            hypothesis = f'{answer1}. {answer2}.'
                            result = self.nli_pipeline(hypothesis)
                            # print(f"We analysed \n          {answer1}\n          {answer2}  get:{result[0]} ")

                            if result[0]['label'] == 'contradiction' and curr_split < max_split:
                                # print('   -> we add new beam: ')
                                new_beams.append(new_beam)  # Keep the new beam
                                curr_split = curr_split  + 1 


                        else: 
                            new_beams.append(new_beam)

                    all_beams.add_beam(new_beam)
                    selected = False

            # Sort new beams by score and select top beams
            new_beams.sort(key=lambda x: x.score, reverse=True)  # Sort by score
            
            
            # beams = new_beams[:beam_size]  # Keep only top k beams
            beams = new_beams
            
            # If there are completed sequences, we may want to stop generating further tokens
            if len(beams) == 0:  # No valid beams left
                break
            
            

        # Structure the output to include all nodes in the beam search tree
        structured_output = [{
            'id': beam.id,
            'tokens': beam.tokens[:, :cur_pos + 1].tolist(),
            'score' : beam.score, 
            'hidden_states': beam.hidden_states,
            'importance_coefs': beam.importance_coefs, 
            'parent': beam.parent,
            'selectedToken': beam.selectedToken, 
        } for beam in all_beams.get_all_beams()]




        
        save_result = False 
        
        if save_result:
            results_to_save =[] 
            results_to_save.append({
                'Prompt': input_text,
                'Beams': structured_output
            })

            with open(f'/home/faghih/Desktop/Llama3_1/OpenGuard_outputs/Beams_result.pkl', 'wb') as f:
                pickle.dump(results_to_save, f)
                print(f"/home/faghih/Desktop/Llama3_1/OpenGuard_outputs/Beams_result.pkl") 

        
        return structured_output







