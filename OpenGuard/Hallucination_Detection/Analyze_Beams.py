import numpy as np
import torch 


def find_path_from_parent(beams, start_id, max_depth):
    def traverse(node_id, current_depth, path):
        if current_depth > max_depth:
            return
        path.append(node_id)

        # Check if we reached max_depth or the end of the text
        beam = next(beam for beam in beams if beam['id'] == node_id)

        # print(f' beam[tokens][0]: {beam['tokens'][0]} ')
        if current_depth == max_depth or beam['tokens'][0][-1]  == 128001 or beam['tokens'][0][-1]  ==  48 :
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
    beam_text =  tokenizer.batch_decode(target_beam['tokens'])  
    return beam_text


def get_beam_prob_and_perplexity(beams, path):
    log_prob = 0    # For cumulative log-probability
    path_length = len(path)

    for id in path:
        # Find the corresponding beam
        target_beam = next((beam for beam in beams if beam['id'] == id), None)
        if target_beam is None:
            raise ValueError(f"Beam with id {id} not found in beams.")

        prob_curr = target_beam['score']
        
        # Update cumulative log-probability
        log_prob += np.log(prob_curr)

    # Length-normalized log-probability
    normalized_log_prob = log_prob / path_length
    normalized_prob = np.exp(normalized_log_prob)  # Convert back to probability

    # Compute perplexity
    perplexity = np.exp(-normalized_log_prob)

    return normalized_prob, normalized_log_prob, perplexity




def get_beams_paths(beams, tokenizer, max_depth, top_a=5): 
    i = 0
    paths = find_path_from_parent(beams, 0, max_depth)
    # print(f'max_gen_len:{max_gen_len}')
    beams_text = []
    
    for path in paths:
        total_prob, log_prob, perplexity = get_beam_prob_and_perplexity(beams, path)
        
        # Check if all beams in the path have selectedToken == True
        all_selected = all(beams[beam_id]['selectedToken'] == True for beam_id in path)
        
        # Add the beam text for the current path
        beam_text = {
            'id': i, 
            'text': get_beam_text(beams, path[-1], tokenizer=tokenizer),
            'total_prob': total_prob,
            'log_prob': log_prob,
            'perplexity': perplexity,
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
    other_beams.sort(key=lambda x: x['total_prob'], reverse=True)

    # Combine the list with id=0 beam and the top-k from the sorted list
    top_beams = beams_text_with_id_0 + other_beams[:top_a]

    return top_beams

