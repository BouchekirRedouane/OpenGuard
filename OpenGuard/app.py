import asyncio
import logging
import os
import traceback
import pandas as pd
import streamlit as st
import requests
import json
from streamlit.components.v1 import html




# Configure Streamlit page
st.set_page_config(
    page_title="OpenGuard Playground",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": "https://git.fortiss.org/depai/openguard",
    },
)

# Configure logger
logger = logging.getLogger("openGuard-playground")
logger.setLevel(logging.INFO)





# Sidebar
st.sidebar.header("OpenGuard Playground [OpenGuard](https://git.fortiss.org/depai/openguard)")
uploaded_file = st.sidebar.file_uploader(
    "Upload OpenGuard rules",
    type="json",
    help="Choose a JSON file containing rules for OpenGuard engine.")


if uploaded_file is not None:
    try:
        file_data = json.load(uploaded_file)
        st.sidebar.success("File uploaded successfully!")
        st.sidebar.write("Uploaded JSON Content:")
        st.sidebar.json(file_data)
    except json.JSONDecodeError as e:
        st.sidebar.error(f"Error reading JSON file: {e}")
    except Exception as e:
        st.sidebar.error(f"Unexpected error: {e}")







# Async Function for LLM API Call
async def ask_LLM_via_api(prompt):
    api_url = "http://10.200.3.64:8000/generate/"
    request_data = {"question": prompt}
    try:
        # Send the POST request to FastAPI
        response = requests.post(api_url, json=request_data)

        if response.status_code == 200:
            result = response.json()
            return result
        else:
            st.error(f"Error from API: {response.status_code}")
            return None
    except requests.RequestException as e:
        st.error(f"Error calling the API: {e}")
        return None






# Main Panel
st.subheader("Prompt")
user_input = st.text_area(label="Enter prompt", height=200, key="prompt_text_input")





def hallucination_check():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        try:
            result_LLM = loop.run_until_complete(ask_LLM_via_api(user_input))
            return result_LLM 
        except Exception as e:
            st.error(f"Error while calling the API: {e}")
            result_LLM = None

        

        






def runOpenGuard():
    results = []

    status_text = "OpenGuard verifying guard rules..."
    
    rules =["Hallucination"]

    with st.status(status_text, expanded=True) as status:
        for rule in rules:
            st.write(f"OpenGuard verifying the rule: {rule} ...")
            hs = hallucination_check()
            results.append(
                {
                    "rule" : rule,
                    "rv_results" : hs,
                } 
            )

        status.update(label="OpenGuard verification complete", state="complete", expanded=False)

    return results







def dispaly_hallucination_result(result_LLM): 
    if result_LLM:
        selected_output = result_LLM.get("selected_output", "No output provided")
        # all_log = result_LLM.get("all_log", "No log provided")
        ans_prob = result_LLM.get("ans_prob", "0")
        st.text_area(label="LLM Output", value=selected_output, height=200)

        try:
            hs = 1 - float(ans_prob)
            hallucination_status = "Yes" if hs >= 0.4 else "No"

            # Correct the dictionary definition
            st_analysis = {
                "Rule": ["Hallucination"],
                "Verification result": [f"{hallucination_status} ({hs:.2f})"]
            }

            # Display results in a subheader and table
            st.subheader("OpenGuard verification results:")
            st.table(pd.DataFrame(st_analysis))


            with st.expander("Hallucination detection result: "):
                try:

                    if isinstance(result_LLM, dict):
                        st.json(result_LLM)  # Show the result_LLM as a JSON
                    else:
                        st.error("Invalid data format for Hallucination Detection Result. Expected a dictionary.")
                        
                except Exception as e:
                    st.error(f"Error displaying Hallucination Detection Result: {e}")
            
            
            

        except ValueError:
            st.error("Invalid probability value returned from API.")
    else:
        st.error("Error while calling the API (LLM Service).")




try:
    with st.form("text_form", clear_on_submit=False):
        submitted = st.form_submit_button("Process")
        if submitted:
            if user_input.strip():
                results = runOpenGuard() 

                for res in results:
                     if res["rule"] == "Hallucination":
                          dispaly_hallucination_result(res["rv_results"])


except Exception as e:
    logger.error(e)
    traceback.print_exc()
    st.error(e)





           