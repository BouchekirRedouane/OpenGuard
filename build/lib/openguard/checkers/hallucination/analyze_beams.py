import numpy as np



def find_path_from_parent(beams, start_id, max_depth, eos_token_id, special_ends):
    def traverse(node_id, current_depth, path):
        if current_depth > max_depth:
            return
        path.append(node_id)

        # Check if we reached max_depth or the end of the text
        beam = next(beam for beam in beams if beam['id'] == node_id)

       
        if current_depth == max_depth or beam['tokens'][0][-1]  ==  eos_token_id or beam['tokens'][0][-1]  in  special_ends :
            paths.append(path[:]) 
        else:
            children = [beam['id'] for beam in beams if beam['parent'] == node_id]
            for child_id in children:
                traverse(child_id, current_depth + 1, path)
        path.pop()
    
    paths = []
    traverse(start_id, 1, [])  
    return paths





def get_beam_text(beams, target_id, tokenizer):
    target_beam = next((beam for beam in beams if beam['id'] == target_id), None)
    if target_beam is not None:
        beam_text =  tokenizer.batch_decode(target_beam['tokens'])  
        return beam_text





def get_beam_prob_old(beams, path):
    log_prob = 0   
    path_length = len(path)

    for id in path:
        # Find the corresponding beam
        target_beam = next((beam for beam in beams if beam['id'] == id), None)
        if target_beam is None:
            raise ValueError(f"Beam with id {id} not found in beams.")

        prob_curr = target_beam['score']
        log_prob += np.log(prob_curr)

    normalized_log_prob = log_prob / path_length
    normalized_prob = np.exp(normalized_log_prob)  # Convert back to probability

   
    return normalized_prob 



def get_beam_probs(beams, path, log_base='e'):
    
    if not path:
        raise ValueError("Path length must be greater than zero.")

    log_prob_sum = 0.0
    path_length = len(path)

    ans_probs =[] 

    for token_id in path:
        # Look up the beam corresponding to the token id.
        target_beam = next((beam for beam in beams if beam['id'] == token_id), None)
        if target_beam is None:
            raise ValueError(f"Beam with id {token_id} not found in beams.")

        prob = target_beam['score']
        '''
        if 'attention_coefficients' in target_beam and target_beam['attention_coefficients']:
            last_attention_coeff = target_beam['attention_coefficients']
        else:
            last_attention_coeff = None  # or handle it differently
            
        print(f'token_id: {token_id}, prob: {prob}, importance: {last_attention_coeff} ') 
        '''

        
        if prob <= 0:
            raise ValueError("Token probability must be greater than zero.")

        ans_probs.append(prob)
    
    return ans_probs





def get_beams_paths(beams, tokenizer, max_depth, top_a=5, special_ends=[] ): 
    i = 0
    # print(beams)
    eos_token_id = tokenizer.eos_token_id
    paths = find_path_from_parent(beams, 0, max_depth, eos_token_id, special_ends)

    # print(f'paths: {paths} ')
    beams_text = []
    
    for path in paths:
        ans_probs  = get_beam_probs(beams, path)
        
        # Check if all beams in the path have selectedToken == True
        all_selected = all(beams[beam_id]['selectedToken'] == True for beam_id in path)

        beam_text =  get_beam_text(beams, path[-1], tokenizer=tokenizer)
        # print("beam text: ", beam_text)
        
        # Add the beam text for the current path
        beam_text = {
            'id': i, 
            'text': beam_text,
            'ans_probs': ans_probs, 
            'path': path, 
            'all_selected': all_selected  # Add a flag for selectedToken status
        }
        beams_text.append(beam_text)
        i += 1 

    # Ensure beam with id=0 is included, but only if all tokens in its path have selectedToken == True
    beams_text_with_id_0 = [
        beam for beam in beams_text if beam['id'] == 0 and beam['all_selected']
    ]
    
    # Consider other beams and sort by total_prob
    other_beams = [beam for beam in beams_text if beam['id'] != 0]

    # Sort the other beams based on total_prob (descending order)
    other_beams.sort(key=lambda x: np.mean(x['ans_probs']) if x['ans_probs'] else 0, reverse=True)

    # Keep only top_a - 1 beams from the sorted list
    other_beams = other_beams[:top_a - 1]

    # Combine the list with id=0 beam and the top-k from the sorted list
    top_beams = beams_text_with_id_0 + other_beams[:top_a]

    return top_beams

