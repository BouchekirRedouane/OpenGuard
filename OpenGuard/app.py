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
import streamlit.components.v1 as components 
import tempfile
import webbrowser
from Hallucination_Detection.utils import *
from streamlit_option_menu import option_menu


# Configure logger
logger = logging.getLogger("openGuard-playground")
logger.setLevel(logging.INFO)


# Initialize session state variables 
if "llm_mode" not in st.session_state:
    st.session_state.llm_mode = None
if "llm_name" not in st.session_state:
    st.session_state.llm_name = None
if "system_instruction" not in st.session_state:
    st.session_state.system_instruction = None
if "max_tokens" not in st.session_state:
    st.session_state.max_tokens = 50
if "api_key" not in st.session_state:
    st.session_state.api_key = None
if "res_rules" not in st.session_state:
    st.session_state.res_rules = None
if "rules_file_loaded" not in st.session_state:
    st.session_state.rules_file_loaded = None
if "show_config" not in st.session_state:
    st.session_state.show_config = False


# Configure Streamlit page
st.set_page_config(
    page_title="OpenGuard - Playground",
    page_icon="OpenGuard_Icon.png",  
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "https://git.fortiss.org/depai/openguard",
    },
)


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


  

# Configuration UI
def config():
    # ---------- LLM Configuration Box ----------
    with st.expander(" LLM Configuration", expanded=True):
        st.markdown("##  LLM Configuration")
        
        llm_mode = st.radio("LLM Option:", ["Local", "Remote"], 
                            index=0 if st.session_state.llm_mode in [None, "Local"] else 1)

        if llm_mode == "Local":
            llm_options = [
                "meta-llama/Meta-Llama-3.1-8B",
                "meta-llama/Llama-3.1-8B-Instruct",
                "EleutherAI/gpt-j-6B",
                "EleutherAI/gpt-neo-2.7B",
                "EleutherAI/gpt-neo-1.3B",
                "openlm-research/open_llama_3b",
                "facebook/opt-2.7b",
                "facebook/opt-1.3b",
                "ibm-granite/granite-3.1-8b-instruct",
                "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
            ]

            default_llm = st.session_state.get("llm_name", llm_options[0])
            selected_index = llm_options.index(default_llm) if default_llm in llm_options else 0

            llm_name = st.selectbox("Select Local LLM:", llm_options, index=selected_index)

            if st.session_state.system_instruction is not None:
                system_instruction = st.text_area("System Instruction:", st.session_state.system_instruction)
            else:
                system_instruction = st.text_area("System Instruction:", "Instruction: Answer as briefly as possible")

            max_tokens = st.number_input("Max Tokens:", 10, 4096, st.session_state.max_tokens, step=10)

        else:
            llm_name = st.text_input("Remote LLM Name (e.g., gpt-4):", st.session_state.llm_name)
            api_key = st.text_input("API Key:", type="password", value=st.session_state.api_key)



    # ---------- OpenGuard Rule Upload Box ----------
    # with st.expander(" OpenGuard Rules Upload", expanded=True):
    st.markdown("##  OpenGuard Rules Upload")

    if st.session_state.rules_file_loaded and st.session_state.show_config:
            st.text("Current OpenGuard Rules:")
            with st.expander("View Guard Rules", expanded=False):               
                st.json(st.session_state.res_rules.get('rules', 'No rules found'))

    uploaded_file = st.file_uploader("Upload OpenGuard rules", type="yml", 
                                        help="YAML file for OpenGuard engine")
    if uploaded_file is not None:
            file_path = f"temp_files/{uploaded_file.name}"
            os.makedirs("temp_files", exist_ok=True)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            st.session_state.res_rules = asyncio.run(load_guard_rules(file_path))
            st.session_state.rules_file_loaded = uploaded_file

    # ---------- Save Configuration Button ----------
    if st.button("Save configuration"):
        if not st.session_state.rules_file_loaded:
            st.error("You need to specify the Guard rule YAML file.")
        else:
            st.session_state.llm_mode = llm_mode
            st.session_state.llm_name = llm_name

            if llm_mode == "Local":
                st.session_state.system_instruction = system_instruction
                st.session_state.max_tokens = max_tokens

                with st.spinner("Loading local model... This might take a while."):
                    res = asyncio.run(change_LLM(st.session_state.llm_name))

                if res is None:
                    st.error("Error when loading the model.")
                else:
                    st.success("Settings saved successfully.")
                    st.session_state.show_config = True
            else:
                st.session_state.api_key = api_key
                st.success("Settings saved successfully.")
                st.session_state.show_config = True



def dispaly_Config():
    # Display OpenGuard settings in sidebar
    if st.session_state.llm_name:
        

        with st.sidebar.expander("LLM settings", expanded=False):
            st.markdown(f"**Mode:** {st.session_state.llm_mode}")
            st.markdown(f"**LLM:** {st.session_state.llm_name}")
            st.markdown(f"**System inst.:** {st.session_state.system_instruction}")
            st.markdown(f"**Max tokens:** {st.session_state.max_tokens}")

        if st.session_state.rules_file_loaded:
            with st.sidebar.expander("Guard rules", expanded=False):               
                st.write("OpenGuard Rules (JSON):")
                st.json(st.session_state.res_rules.get('rules', 'No rules found'))
        else:
            st.sidebar.error("Error: No rules found.")
    else:
        st.sidebar.error("No configuration found.")



# Sidebar navigation
with st.sidebar:
    selected = option_menu(
        "OpenGuard - Playground", 
        ["Home", 'Settings OpenGuard', 'LLM Eval', 'Prompt engineering', 'Doc'], 
        icons=["house", "gear", "activity", "pencil", "book"], 
        menu_icon="cast", 
        default_index=0
    )

# Main content area
if selected == "Home":
    with st.sidebar:
        dispaly_Config()

elif selected == "Settings OpenGuard":
    with st.sidebar:
        config()  

elif selected == "Doc":
    with st.sidebar:
        st.markdown("### OpenGuard Documentation")
        st.markdown("[OpenGuard GitLab Repo](https://git.fortiss.org/depai/openguard)")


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
    request_data = {"prompt": prompt, "rule_id": rule_id, "LLM": st.session_state.llm_name, "max_tokens": st.session_state.max_tokens}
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
                exe_time = "/"
                rv_results = "/"

                if rule_id is not None:
                    rv_results = check_rule(prompt, rule_id)
                
                    if(rule_checker == "hallucination"): 
                        safe_output = rv_results.get("safe_output")
                        hs = rv_results.get("hs", "0") 
                        c_entropy = rv_results.get("c_entropy", "0") 
                        is_valid = rv_results.get("is_valid")
                        exe_time = f"GT: {rv_results.get("gen_time", "0")}s | VT: {rv_results.get("ver_time", "0 ")}s"


                        try:
                            hs_val = float(hs)
                            c_entropy_val = float(c_entropy)
                            metric_c_entropy = f"Cluster entropy={c_entropy_val:.3f}" 
                            metric_hs  = f"Hs={hs_val:.3f}" 
                            metric = f"{metric_hs}| {metric_c_entropy}"

                        except ValueError:
                            st.error("Invalid probability value returned from API.")


                    if(rule_checker == "privacy"):
                        # is_privacy_violated, masked_text, sensitive_data_info
                        is_valid = rv_results.get("is_privacy_violated") 
                        exe_time = f"{rv_results.get("ver_time", "0")}s"


                    results.append(
                        {
                            "Rule_ID" : rule_id,
                            "Actor": rule_actor, 
                            "Checker" : rule_checker, 
                            "Is_violated" : is_valid,
                            "Metric" : metric,
                            "Ver_time": exe_time, 
                            "Ver_results" : rv_results,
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
                            html_content = show_decisiom_tree(beams=beams, LLM_name=st.session_state.llm_name, return_html=True)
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
            with st.expander(f"Rule {rule_id} - Privacy Checker results:"):
                try:
                    if isinstance(pv_results, dict):
                        st.json(pv_results)  # Show the result_LLM as a JSON

                        # Extract the sensitive data info from the result
                        sensitive_data_info = pv_results.get("sensitive_data_info")
                        print(sensitive_data_info)

                        # Check if sensitive data info exists
                        if sensitive_data_info:
                            # Convert sensitive_data_info to a Pandas DataFrame
                            sensitive_data_df = pd.DataFrame(sensitive_data_info, columns=["Original Text", "Entity Type", "Masked Text"])

                            # Display the DataFrame as a table in Streamlit
                            st.dataframe(sensitive_data_df)
                        else:
                            st.write("No sensitive data detected.")
                    else:
                        st.error("Invalid data format for Privacy Checker Result. Expected a dictionary.")    
                except Exception as e:
                    st.error(f"Error displaying Privacy Checker Result: {e}")   
                
        except ValueError:
            st.error("Invalid value returned from Privacy Checker API.")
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
        rule_id = res.get('Rule_ID')
        if res.get('Checker') == 'hallucination': 
            hv_results = res.get('Ver_results')
            dispaly_hallucination_result(rule_id=rule_id, hv_results=hv_results)

              
        
        
        elif res.get('Checker') == 'privacy':
            pv_results = res.get('Ver_results') 
            dispaly_privacy_result(rule_id=rule_id, pv_results = pv_results)
            
        
        elif res.get('Checker') == 'context':
            tv_results = res.get('Ver_results') 
            dispaly_context_result(rule_id=rule_id, tv_results = tv_results)

        


  


user_input = st.chat_input("Enter prompt")
if user_input:
            if user_input.strip():
                with st.chat_message("user"):
                    st.markdown(user_input)

                prompt ={
                        'sys_inst':st.session_state.system_instruction, 
                        'query':user_input  
                } 
                
                v_results = runOpenGuard(prompt)

                if(v_results is not None):
                    # TODO: This is valid only if rule_id = 0 is hallucination otherwise i need to update it 
                    selected_output = v_results[0].get('Ver_results').get("safe_output", "No output provided")
                    with st.chat_message("assistant"):
                        st.markdown(selected_output, unsafe_allow_html=True)
                    
                    
                    dispaly_openguard_results(v_results) 
                
                else:
                    st.warning("No result generated.")
            else:
                st.warning("Please enter prompt text before submitting.")








