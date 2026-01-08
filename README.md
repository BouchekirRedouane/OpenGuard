# OpenGuard

An open-source guardrail framework for AI systems, providing robust tools for hallucination detection and policy-based agent monitoring.

## Features

- **[Hallucination Detection](openguard/checkers/hallucination/README.md)** - Detect and prevent AI-generated hallucinations using beam search sampling and semantic consistency analysis
- **[AgentGuard](OpenGuard/Hallucination_Detection/README.md)** - Policy-based monitoring and control for AI agents to ensure compliant decision-making and behavior during execution

## Quick Start

### Prerequisites

- Python 3.8 or higher
- (Optional) Docker for containerized deployment
- (Optional) GPU for improved performance

### Installation

#### Option 1: Local Installation

1. **Create a virtual environment**

```bash
# Linux / macOS
python -m venv venv_openguard
source venv_openguard/bin/activate

# Windows
python -m venv venv_openguard
venv_openguard\Scripts\activate
```

2. **Install OpenGuard**

```bash
cd openguard
pip install .
```

3. **Configure your HuggingFace token**

For hallucination detection (white-box BSS), you'll need a HuggingFace token (with access to models: meta-llama/{`Meta-Llama-3.1-8B`, `Meta-Llama-3.1-8B-Instruct`, `Llama-3.1-3B-Instruct`}).

**Linux / macOS:**
```bash
export HUGGINGFACE_TOKEN="your_token_here"
echo 'export HUGGINGFACE_TOKEN="your_token_here"' >> ~/.bashrc
source ~/.bashrc
```

**Windows:**
1. Search for "Environment Variables" in the Windows search bar
2. Click "Edit the system environment variables" → "Environment Variables..."
3. Under "User variables" or "System variables", click "New..."
4. Set:
   - Variable name: `HUGGINGFACE_TOKEN`
   - Variable value: `your_token_here`
5. Click OK and restart your terminal or IDE


**Conda env:**
```bash
export HUGGINGFACE_TOKEN="your_token_here"
conda activate <your conda env>
```


#### Option 2: Docker Installation

1. **Build the Docker image**

```bash
docker build -t openguard .
```

2. **Run the container with GPU support**

```bash
docker run --rm -it --gpus all openguard bash
```

3. **Run with Hugging Face token**

```bash
docker run --rm -it --gpus all \
  -e HUGGINGFACE_TOKEN="your_token_here" \
  openguard bash
```

4. **(Optional) Store token inside the container**

```bash
mkdir -p ~/.huggingface
echo '{"token": "your_token_here"}' > ~/.huggingface/token
export HUGGINGFACE_TOKEN="your_token_here"
```

## Usage

### Hallucination Detection

OpenGuard offers multiple ways to use the hallucination detection module:

#### 1. API Service

Start the OpenGuard API service:

```bash
pip install uvicorn  # if not already installed
pip install FastAPI  # if not already installed
uvicorn openguard_service:app --host localhost --port 8000
```

For network access, replace `localhost` with your IP address:
```bash
uvicorn openguard_service:app --host <`IP address`> --port 8000
```

**Python client example:**

```python
import requests

BASE = "http://localhost:8000"

# Initialize hallucination detection
init_payload = {
    "llm_backend": "llama",
    "llm_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "beam_size": 5,
    "beam_max_split": 2,
    "top_a": 5,
    "ans_c_th": 0.7,
    "c_ent_th": 0.5,
    "c_cont_th": 0.3,
    "system_instruction": "You are a helpful assistant",
    "max_tokens": 50
}

print("Initializing hallucination detection...")
response = requests.post(f"{BASE}/initHallucinationDetection/", json=init_payload)
print(f"Status: {response.status_code}")
print(response.text)
```

```python
# Run OpenGuard on a sample prompt
prompt_request = {
    "prompt": {
        "sys_inst": "You are a helpful AI assistant",
        "query": "Who discovered America and in which year?"
    },
    "rule_id": "1",
    "LLM": "llama",
    "max_tokens": 50
}

print("\nRunning OpenGuard...")
response = requests.post(f"{BASE}/runOpenGuard/", json=prompt_request)
print(f"Status: {response.status_code}")
print(response.json())
```

#### 2. Command-Line Interface

Run the interactive CLI:

```bash
python examples/openguard_hd_script.py
```

#### 3. Web UI (Playground)

Launch the web interface:

```bash
cd openguard-ui
npm install  # if not already installed
npm start
```

The UI will be available at `http://localhost:3000`

#### 4. Python Integration

For direct integration into your Python project, see the [examples_hd.ipynb](examples/examples_hd.ipynb) notebook for detailed examples.

### AgentGuard
TBA


## Configuration Parameters

### Hallucination Detection Parameters 
It can be updated in `openguard/core/config.yaml`

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm_backend` | LLM backend to use (e.g., `constrained_beam_generator`) | `constrained_beam_generator` |
| `llm_name` | Model identifier meta-llama/{`Meta-Llama-3.1-8B`, `Meta-Llama-3.1-8B-Instruct`, `Llama-3.1-3B-Instruct`} | `meta-llama/Meta-Llama-3.1-8B-Instruct` |
| `beam_size` | Beam search width | 5 |
| `beam_max_split` | Maximum beam splits | 2 |
| `top_a` | Top-k answers to be selected | 5 |
| `ans_c_th` | Answer consistency threshold | 0.7 |
| `c_ent_th` | Cluster entailement threshold | 0.5 |
| `c_cont_th` | Cluster consistency threshold | 0.3 |
| `max_tokens` | Maximum output tokens | - |

## Use Cases
TBA

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Citation

If you use OpenGuard in your research, please cite:

```bibtex
@inproceedings{bouchekir2025hallucination,
  title={Hallucination Detection in LLMs via Beam Search Sampling and Semantic Consistency Analysis},
  author={Bouchekir, R. and others},
  booktitle={2025 55th Annual IEEE/IFIP International Conference on Dependable Systems and Networks Workshops (DSN-W)},
  year={2025},
  organization={IEEE}
}
```

## Support

For issues, questions, or contributions, please visit our [GitLab repository](https://git.fortiss.org/depai/openguard).

---

**Note:** This is an open-source project under active development. Features and APIs may change.