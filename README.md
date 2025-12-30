# OpenGuard

## Project Overview
OpenGuard is an open-source guardrail framework designed to improve the reliability of interactions with Large Language Models (LLMs). It provides runtime monitoring and enforcement mechanisms to ensure that both user inputs and model outputs comply with predefined rules.

### Key Objectives
The primary objectives of OpenGuard are to develop core guardrail techniques that enable: 
- [Hallucination Detection](OpenGuard/Hallucination_Detection/README.md)
- [AgentGuard]: (OpenGuard/Hallucination_Detection/README.md) Policy-based monitoring and control of AI agents to ensure compliant decision-making and behavior during execution.

### Workflow and Architecture
The following diagram (Figure 1) illustrates OpenGuard's primary components and workflow, 
highlighting the integration between user-defined guard rules, rule processing, and enforcement actions.

![OpenGuard Architecture](OpenGuard_Architecture.png)
*Figure 1: OpenGuard's primary components and workflow.*


## Installation and Setup

### 1. Create a Virtual Environment 
```bash
python -m venv venv_test
source venv_test/bin/activate   # Linux / macOS
venv_test\Scripts\activate      # Windows 
```

### 2.  Install OpenGuard from the Local Folder
```bash
pip install .
```


### 3. Configure Your Huggingface Token
For Hallucination detection (white-box BSS), you need to configure huggingface token. 
For Linux / macOS: 
```bash
echo 'export HUGGINGFACE_TOKEN="your_token_here"' >> ~/.bashrc
source ~/.bashrc
```
For Windows:
- Search for Environment Variables in the Windows search bar
- Click Edit the system environment variables → Environment Variables…
- Under User variables or System variables, click New…
- Set:
    - Variable name: HUGGINGFACE_TOKEN
    - Variable value: your_token_here
    - Click OK and restart your terminal or IDE

### 4. Run Hallucination Detection
Using the CLI:
```bash
python examples/openguard_hd_script.py 
```

Using API: 
First run: 
```bash
uvicorn openguard_service:app --host 10.200.3.64 --port 8000
```
In another terminal run: 
```bash
cd openguard-ui
npm start
```


## Installation and Setup using Docker Setup
Build the Docker Image
```bash
docker build -t openguard .
```

Run the Container (GPU Enabled)
```bash
docker run --rm -it --gpus all openguard bash
```

Run with Hugging Face Token
```bash
docker run --rm -it --gpus all \
  -e HUGGINGFACE_TOKEN="your_token_here" \
  openguard bash
```

Optional: Store Token Inside the Container
```bash
echo '{"token": "your_token_here"}' > ~/.huggingface/token
export HUGGINGFACE_TOKEN="your_token_here"
```
### 4. Run Hallucination Detection inside container
Using the CLI:
```bash
python examples/openguard_hd_script.py 
```

Using API:
First run:
```bash
uvicorn openguard_service:app --host 10.200.3.64 --port 8000
```
In another terminal run: 
```bash
cd openguard-ui
npm start
```


## Use cases 
TBC 