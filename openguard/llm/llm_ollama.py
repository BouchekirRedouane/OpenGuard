import json
import requests
import logging
from dotenv import load_dotenv
import os
import time
from openguard.llm.llm_base import BaseLLM
from openguard.utils.logging import OpenGuardLogger

# Load API key from .env
load_dotenv()
API_KEY = os.getenv("OLLAMA_API_KEY")

_available_models = [
    'gpt-oss:120b',
    'gemma3:27b-it-q8_0',
    'nomic-embed-text:latest',
    'deepseek-r1:32b',
    'deepseek-r1:8b',
    'qwen2.5-coder:32b',
    'qwen2.5-coder:7b',
    'qwen3:8b',
    'falcon3:7b',
    'falcon3:3b',
    'llama3.2:3b',
    'llama3.1:latest',
    'siemens-ie-gpt-oss-20b:latest',
    'siemens-s-gpt-oss-20b:latest',
    'hf.co/BioMistral/BioMistral-7B-GGUF:Q5_K_M',
    'hf.co/mradermacher/qwen3-8b-physics-i1-GGUF:Q5_K_M',
    'llama3.2:latest',
    'gpt-oss:20b',
    'qwen3:32b'
]

class OllamaLLM(BaseLLM):
    """
    Ollama-based policy generator using Fortiss Ollama API with token authentication.
    """

    def __init__(self, model_name: str = "gpt-oss:120b", host: str = "https://ollama.fortiss-demo.org"):
        """
        Initialize with model name and host URL.
        """
        if model_name not in _available_models:
            raise ValueError(
                f"Model '{model_name}' is not available. "
                f"Available models: {_available_models}"
            )
        self.model_name = model_name
        self.base_url = host.rstrip("/") + "/api"
        self.token = None
        self.token_expiry = 0  # UNIX timestamp

    # ---------------------------
    # Token handling
    # ---------------------------
    def _get_token(self):
        """Fetch a short-lived token"""
        url = f"{self.base_url}/get-token"
        headers = {"api-key": API_KEY}
        response = requests.post(url, headers=headers)
        response.raise_for_status()
        data = response.json()
        self.token = data.get("access_token")
        self.token_expiry = time.time() + data.get("expires_in", 3600) - 10
        return self.token

    def _ensure_token(self):
        """Ensure token is valid and refresh if expired"""
        if self.token is None or time.time() >= self.token_expiry:
            self._get_token()
        return self.token

    # ---------------------------
    # Generate completion
    # ---------------------------
    def _ollama_completion(self, prompt: str, max_tokens: int = 1024) -> str:
        """
        Query Fortiss Ollama API and return full response as a single string.
        Does not print or stream output.
        """
        token = self._ensure_token()
        url = f"{self.base_url}/generate"

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": False  # No streaming
        }

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json"
        }

        response = requests.post(url, json=payload, headers=headers)
        response.raise_for_status()
        
        # The API may return a list of token chunks, we concatenate them
        data = response.json()
        
        # Handle both streamed and non-streamed formats
        if isinstance(data, list):
            output = "".join([chunk.get("response", "") for chunk in data])
        else:
            output = data.get("response", "")

        return output.strip()


    # ---------------------------
    # Public interface
    # ---------------------------
    def llm_completion(self, prompt: str) -> str:
        # logger.info(f"Invoking [OllamaLLM/{self.model_name}] at {self.base_url}")
        return self._ollama_completion(prompt)
