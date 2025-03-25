import asyncio
import logging
import os
import traceback
import pandas as pd
import streamlit as st
import requests
import json
from streamlit.components.v1 import html
import yaml
import streamlit as st

import aiohttp
import os
import streamlit.components.v1 as components 

import tempfile
import webbrowser

from Hallucination_Detection.utils import *


# Configure Streamlit page
st.set_page_config(
    page_title="OpenGuard - Playground",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "https://git.fortiss.org/depai/openguard",
    },
)



# Configure logger
logger = logging.getLogger("openGuard-playground")
logger.setLevel(logging.INFO)



# Async Function for loading guard rule file
async def load_guard_rules(file_path):
    api_url = "http://10.200.3.64:8000/loadrules/"
    request_data = {"file_path": file_path}  # Send the correct file path in the request
    try:
        # Send the POST request to FastAPI using aiohttp for async
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, json=request_data) as response:
                # print(f'Response Status: {response.status}')
                if response.status == 200:
                    result = await response.json()
                    return result
                else:
                    error_message = await response.text()  # Capture the response body as text
                    st.error(f"Error from API: {response.status} - {error_message}")
                    return None
    except aiohttp.ClientError as e:
        st.error(f"Error calling the API: {e}")
        return None




# Async Function for loading guard rule file
async def change_LLM(LLM):
    api_url = "http://10.200.3.64:8000/change_LLM/"
    request_data = {"LLM": LLM}  # Send the correct file path in the request
    try:
        # Send the POST request to FastAPI using aiohttp for async
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, json=request_data) as response:
                if response.status == 200:
                    result = await response.json()
                    return result
                else:
                    error_message = await response.text()  # Capture the response body as text
                    st.error(f"Error from API: {response.status} - {error_message}")
                    return None
    except aiohttp.ClientError as e:
        st.error(f"Error calling the API: {e}")
        return None



# Sidebar
st.sidebar.header("OpenGuard Playground \n [OpenGuard](https://git.fortiss.org/depai/openguard)")


# Selecting LLM
llm_options = [
            "",
            "meta-llama/Meta-Llama-3.1-8B",
            "meta-llama/Llama-3.1-8B-Instruct",
            "EleutherAI/gpt-j-6B",
            "EleutherAI/gpt-neo-2.7B",
            "EleutherAI/gpt-neo-1.3B",
            "openlm-research/open_llama_3b" 
            "facebook/opt-2.7b",  
            "facebook/opt-1.3b",
            "ibm-granite/granite-3.1-8b-instruct",    
            "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"  
        ]



if 'previous_llm' not in st.session_state:
    st.session_state.previous_llm = None


selected_llm = st.sidebar.selectbox("Select LLM", llm_options, help="Choose the LLM to use for inference")


if selected_llm != st.session_state.previous_llm and selected_llm != "":
    # Update the session state with the new selection
    st.session_state.previous_llm = selected_llm
    print("Trigger changing the LLM")
    asyncio.run(change_LLM(selected_llm)) 

    


# System prompt input
sys_inst = st.sidebar.text_area("System Instruction:", "Instruction: Answer as briefly as possible")



max_tokens_input = st.sidebar.text_input("Max Tokens (10-4096)", value="50", help="Enter the max number of tokens")
try:
    max_tokens = int(max_tokens_input)  
    if max_tokens < 10:
        max_tokens = 10  
    elif max_tokens > 4096:
        max_tokens = 4096  
except ValueError:
    st.sidebar.warning("Please enter a valid number for max tokens.")
    max_tokens = 1024  






# Initialize session state variables if they don't exist
if "res_rules" not in st.session_state:
    st.session_state.res_rules = None
if "rules_file_loaded" not in st.session_state:
    st.session_state.rules_file_loaded = False

# If the file is not yet loaded, display the file uploader
if not st.session_state.rules_file_loaded:
    uploaded_file = st.sidebar.file_uploader(
        "Upload OpenGuard rules",
        type="yml",
        help="Choose a YAML file containing rules for OpenGuard engine."
    )

    if uploaded_file is not None:
        try:
            # Ensure the 'temp_files' directory exists
            os.makedirs("temp_files", exist_ok=True)
            
            # Save the file locally in 'temp_files' directory
            file_path = f"temp_files/{uploaded_file.name}"

            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            st.sidebar.success("File uploaded successfully!")

            # Check if res_rules is already stored in session state
            if "res_rules" not in st.session_state or st.session_state.res_rules is None:
                res_rules = asyncio.run(load_guard_rules(file_path))  # Load rules
                st.session_state.res_rules = res_rules  # Store in session state
            else:
                res_rules = st.session_state.res_rules  # Retrieve from session state
            
            # Mark the file as loaded
            st.session_state.rules_file_loaded = True

            # Rerun the script to hide the file uploader immediately
            st.rerun()  # Use the new rerun function

        except yaml.YAMLError as e:
            st.sidebar.error(f"Error reading YAML file: {e}")
        except Exception as e:
            st.sidebar.error(f"Unexpected error: {e}")

# Only show the file uploader if the file is not loaded
if st.session_state.rules_file_loaded:
    
    option = st.sidebar.radio(
        "View OpenGuard Rules (Select an option to display the guard rules)", 
        ("Hide the guard rules", "Show Rules", "Show Rules in Table")
    )


    res_rules = st.session_state.res_rules  # Retrieve the rules from session state


    if res_rules:
        if option == "Show Rules":
            # Display the rules inside the sidebar in JSON format when the user selects 'Show Rules'
            st.sidebar.write("OpenGuard Rules (JSON):")
            st.sidebar.json(res_rules.get('rules', 'No rules found'))
            
        elif option == "Show Rules in Table":
            # Display the rules inside the sidebar in table format when the user selects 'Show Rules in Table'
            rules = res_rules.get('rules', [])
            
            # Convert the rules to a Pandas DataFrame
            df_rules = pd.DataFrame(rules)
            
            # Display the table in the sidebar
            st.sidebar.write("OpenGuard Rules (Table):")
            st.sidebar.dataframe(df_rules)
    else:
        st.sidebar.write("Error: No rules found.")









# Main Panel
# st.subheader("Prompt")
#user_input = st.text_area(label="Enter prompt", height=150, key="prompt_text_input")



# Async Function for LLM API Call using aiohttp
async def call_service_get_all_rules():
    api_url = "http://10.200.3.64:8000/getrules/"
    try:
        # Send the POST request to FastAPI using aiohttp
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url) as response:
                if response.status == 200:
                    result = await response.json()
                    return result
                else:
                    st.error(f"Error from API: {response.status}")
                    return None
    except aiohttp.ClientError as e:
        st.error(f"Error calling the API: {e}")
        return None


def get_all_rules():
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result_rules = loop.run_until_complete(call_service_get_all_rules())
        return result_rules 
    except Exception as e:
        st.error(f"Error while calling the API: {e}")
        result_rules = None




# Async Function for LLM API Call using aiohttp
async def call_service_checker(prompt, rule_id, timeout=3000):
    api_url = "http://10.200.3.64:8000/runOpenGuard/"
    request_data = {"prompt": prompt, "rule_id": rule_id, "LLM": selected_llm, "max_tokens": max_tokens}
    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(api_url, json=request_data, timeout=timeout) as response:
                if response.status == 200:
                    result = await response.json()
                    return result
                else:
                    st.error(f"Error from API: {response.status}")
                    return None
    except asyncio.TimeoutError:
        st.error("API call timed out.")
        return None
    except aiohttp.ClientError as e:
        st.error(f"Error calling the API: {e}")
        return None


def check_rule(user_input, rule_id):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        result_check = loop.run_until_complete(call_service_checker(user_input, rule_id))
        # print(result_check)
        return result_check 
    except Exception as e:
        st.error(f"Error while calling the API: {e}")
        result_check = None



def runOpenGuard(prompt):
    results = []
    status_text = "OpenGuard verifying guard rules: "
    rules =get_all_rules()
    # print(rules)
    if len(rules) == 0:
        st.error("No valid rule provided.")
        return None
    else:
        with st.status(status_text, expanded=True) as status:
            for rule in rules:
                rule_id = rule.get("rule_id") 
                rule_checker = rule.get("checker") 
                rule_actor = rule.get("actor")

                
                st.write(f" • Processing rule {rule_id} : [{rule_actor} | {rule_checker}] ...")
                

                is_valid = "/"
                metric = "/"
                hs = "/"
                c_entropy = "/"
                exe_time = "/"

                if rule_id is not None:
                    rv_results = check_rule(prompt, rule_id)
                    safe_output = rv_results.get("safe_output")

                    if(rule_checker == "hallucination"): 
                        hs = rv_results.get("hs", "0") 
                        c_entropy = rv_results.get("c_entropy", "0") 
                        is_valid = rv_results.get("is_valid")
                        exe_time = f"GT: {rv_results.get("gen_time", "0")}s | VT: {rv_results.get("ver_time", "0 ")}s"


                        try:
                            hs_val = float(hs)
                            c_entropy_val = float(c_entropy)
                            metric_c_entropy = f"Cluster entropy={c_entropy_val:.3f}" 
                            metric_hs  = f"hs={hs_val:.3f}" 

                        except ValueError:
                            st.error("Invalid probability value returned from API.")




                    results.append(
                        {
                            "rule_id" : rule_id,
                            "actor": rule_actor, 
                            "checker" : rule_checker, 
                            "is_valid" : is_valid,
                            "metric (hs)" : metric_hs,
                            "metric (CE)" : metric_c_entropy, 
                            "Ver_time": exe_time, 
                            "rv_results" : rv_results,
                        } 
                    )

                else:
                    results.append(
                        {
                            "rule_id" : rule_id,
                            "actor": rule_actor, 
                            "checker" : rule_checker, 
                            "is_valid" : is_valid, 
                            "Ver_time": exe_time, 
                            "Ver_time": exe_time, 
                            "rv_results" : rv_results,
                        } 
                    )


            status.update(label="OpenGuard verification complete", state="complete", expanded=False)

        return results




def dispaly_hallucination_result(rule_id, hv_results): 
    if hv_results:
        try:            
            with st.expander(f"Rule {rule_id} - Hallucination Detection results:"):
                try:
                    if isinstance(hv_results, dict):
                        filtered_results = {k: v for k, v in hv_results.items() if k != "beams"}
                        st.json(filtered_results)

                        beams = hv_results.get('beams')
                        if beams:
                            html_content = show_decisiom_tree(beams=beams, LLM_name=selected_llm, return_html=True)
                            components.html(html_content, height=800)
                    else:
                        st.error("Invalid data format for Hallucination Detection Result. Expected a dictionary.")    
                except Exception as e:
                    st.error(f"Error displaying Hallucination Detection Result: {e}")    
        except ValueError:
            st.error("Invalid probability value returned from API.")
    else:
        st.error("Error while calling the API (LLM Service).")




def dispaly_privacy_result(rule_id, pv_results):
    if pv_results:
        try:            
            with st.expander(f"Rule {rule_id} -  Privacy Checker results:"):
                try:
                    if isinstance(pv_results, dict):
                        st.json(pv_results)  # Show the result_LLM as a JSON
                    else:
                        st.error("Invalid data format for Hallucination Detection Result. Expected a dictionary.")    
                except Exception as e:
                    st.error(f"Error displaying Privacy Checker Result: {e}")   
                
        except ValueError:
            st.error("Invalid probability value returned from API.")
    else:
        st.error("Error while calling the API (LLM Service).")





def dispaly_context_result(rule_id, tv_results):
    if tv_results:
        try:            
            with st.expander(f"Rule {rule_id} - Context Checker results:"):
                try:
                    if isinstance(tv_results, dict):
                        st.json(tv_results)  # Show the result_LLM as a JSON
                    else:
                        st.error("Invalid data format for Hallucination Detection Result. Expected a dictionary.")    
                except Exception as e:
                    st.error(f"Error displaying context Checker Result: {e}")   
                
        except ValueError:
            st.error("Invalid probability value returned from API.")
    else:
        st.error("Error while calling the API (LLM Service).")





def dispaly_openguard_results(v_results):

    df_v_results = pd.DataFrame(v_results)
    st.subheader("OpenGuard Verification Results:")
    st.dataframe(df_v_results)


    for res in v_results:
        rule_id = res.get('rule_id')
        if res.get('checker') == 'hallucination': 
            hv_results = res.get('rv_results')
            dispaly_hallucination_result(rule_id=rule_id, hv_results=hv_results)

              
        
        
        elif res.get('checker') == 'privacy':
            pv_results = res.get('rv_results') 
            dispaly_privacy_result(rule_id=rule_id, pv_results = pv_results)
            
        
        elif res.get('checker') == 'context':
            tv_results = res.get('rv_results') 
            dispaly_context_result(rule_id=rule_id, tv_results = tv_results)

        


  


user_input = st.chat_input("Enter prompt")
if user_input:
            

            if user_input.strip():
                with st.chat_message("user"):
                    st.markdown(user_input)

                prompt ={
                        'sys_inst':sys_inst, 
                        'query':user_input  
                } 
                
                v_results = runOpenGuard(prompt)

                if(v_results is not None):
                    # TODO: This is valid only if rule_id = 0 is hallucination otherwise i need to update it 
                    selected_output = v_results[0].get('rv_results').get("safe_output", "No output provided")
                    with st.chat_message("assistant"):
                        st.markdown(selected_output, unsafe_allow_html=True)
                    
                    
                    dispaly_openguard_results(v_results) 
                
                else:
                    st.warning("No result generated.")
            else:
                st.warning("Please enter prompt text before submitting.")








