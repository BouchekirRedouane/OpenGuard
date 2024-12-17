import networkx as nx
from pyvis.network import Network
import webbrowser
import tkinter as tk
from tkinter import Tk, Button
import numpy as np



# Function to compute hierarchical positions (inverted Y-coordinate for root at the top)
def set_tree_positions(G, root, level=0, pos=None, parent=None, width=1.0, xcenter=0.5):
    if pos is None:
        pos = {}
    pos[root] = (xcenter, level)  # Position the root at the top and children below it
    children = list(G.neighbors(root))
    
    if len(children) != 0:
        dx = width / len(children)
        nextx = xcenter - width / 2 - dx / 2
        for child in children:
            nextx += dx
            pos = set_tree_positions(G, child, level + 1, pos=pos, parent=root, width=dx, xcenter=nextx)
    return pos




def show_decisiom_tree(beams, tokenizer, return_html=False): 
    # Create a directed graph
    G = nx.DiGraph()

    # Initialize the PyVis Network object
    net = Network(height="100vh", width="100%", notebook=False, cdn_resources='in_line',select_menu=True)


    # Add nodes and edges to the PyVis network and NetworkX graph
    for node in beams:
        node_id = node['id']
        
        
        parent_id = node['parent']
        # print(f'node: {node_id} and parent: {parent_id}')
        
        if parent_id is None:
            token = tokenizer.batch_decode(node['tokens'])  
        else:
            token = tokenizer.decode(node['tokens'][0][-1])
        
        
        probability = node['score']
        label = f"Node_{node_id}\n Token: {token} \n  Prob: {probability:.02f}"
        
        details_text = ""
        
            
        
        tokens = node['tokens'][0]  # Extract the fst (and only) list of tokens
        if node['importance_coefs'] is not None and len(node['importance_coefs']) > 0:
            
            # Iterate and build the formatted text
            for token, coef in zip(tokens, node['importance_coefs']):
                token_label = tokenizer.decode(token)  # Decode the token
                details_text += f"Token: ({str(token_label)} | {coef:.6f})\n"
        
        if node['hidden_states'] is not None and len(node['hidden_states']) > 0:
            hs = node['hidden_states'][0] 
            details_text += f"\n\n Hidden states: Nb. layers: {len(node['hidden_states']) }, for eahc layer:  {hs[0].shape}" 
            
        
        # Set color based on selectedToken value
        node_color = '#FF6347' if node['selectedToken'] else '#87CEFA' 
        
        # Add node to PyVis network and NetworkX graph with the color condition
        net.add_node(node_id, label=label, shape='box', font={'size': 14, 'align': 'center'}, 
                    title=details_text, color=node_color)
        G.add_node(node_id, label=label)


        # Add an edge to NetworkX graph if there is a parent
        if parent_id is not None:
            G.add_edge(parent_id, node_id)
            net.add_edge(parent_id, node_id)
            # print(f'we added a edge between {parent_id} and {node_id}')

    # Set hierarchical positions for nodes (tree layout simulation)
    positions = set_tree_positions(G, root= beams[0]['id'])

    # Apply positions to the network nodes
    for node_id, (x, y) in positions.items():
        node = net.get_node(node_id)  # Get the node using its ID
        node['x'] = x * 3000  # Scale x position
        node['y'] = y * 100  # Scale y position

    # Disable physics to prevent movement of nodes
    net.set_options("""
        var options = {
            "physics": {
                "enabled": false
            }
        }
    """)


    # net.show("beam_search_tree.html", notebook=False)


    if return_html:
        return net.generate_html()
    
    else:
        net.show("beam_search_tree.html", notebook=False)
        file_name = "beam_search_tree.html"
        net.save_graph(file_name)
        return file_name





