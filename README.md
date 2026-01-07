# OpenGuard
OpenGuard is an open-source guardrail framework that enable: 
- [Hallucination Detection](openguard/checkers/hallucination/README.md)
- [AgentGuard]: (OpenGuard/Hallucination_Detection/README.md) Policy-based monitoring and control of AI agents to ensure compliant decision-making and behavior during execution.

## Installation and Setup

### 1. Create a Virtual Environment 
```bash
python -m venv venv_test
source venv_test/bin/activate   # Linux / macOS
venv_test\Scripts\activate      # Windows 
```

### 2.  Install OpenGuard from the Local Folder
```bash
cd openguard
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

### 4. Run OpenGuard
#### 4.1. Run Hallucination Detection
Using the CLI:
```bash
python examples/openguard_hd_script.py 
```

Using API: 
First run: 
```bash
uvicorn openguard_service:app --host <@IP|localhost> --port 8000
Example: uvicorn openguard_service:app --host 10.200.3.64 --port 8000
```



In another terminal run: 
```bash
cd openguard-ui
npm start
```

#### 4.1. Run AgentGuard
TBA

## Installation and Setup using Docker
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

### 4. Run OpenGuard 
#### 4.1. Run Hallucination Detection inside container
Using the CLI:
```bash
python examples/openguard_hd_script.py 
```

Using API:

Install :
```bash
http://localhost:8000
```

Then run: 
```bash
uvicorn openguard_service:app --host 10.200.3.64 --port 8000
```

To open UI, in another terminal run: 
```bash
cd openguard-ui
npm start
```

#### 4.2. Run AgentGuard

## Use cases 
TBC 



## References  
[Bouchekir et al., 2025] R. Bouchekir, et al. *"Hallucination Detection in LLMs via Beam Search Sampling and Semantic Consistency Analysis."* **2025 55th Annual IEEE/IFIP International Conference on Dependable Systems and Networks Workshops (DSN-W)**. IEEE, 2025.
