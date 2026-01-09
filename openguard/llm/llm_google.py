import json
import requests
from dotenv import load_dotenv
import os
from openguard.llm.llm_base import BaseLLM
from openguard.utils.logging import OpenGuardLogger


_AVAILABLE_GOOGLE_MODELS = [
    "gemini-2.5-pro-preview-03-25",
    "gemini-2.5-pro-preview-05-06",
    "gemini-2.5-pro-preview-06-05",
    "gemini-2.5-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-exp",
    "gemini-2.0-flash-001",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-lite-001",
    "gemini-2.0-flash-lite-preview-02-05",
    "gemini-2.0-pro-exp-02-05",
    "gemini-2.0-flash-thinking-exp-01-21",
    "gemini-1.5-flash",            
    "gemini-1.5-flash-8b",         
    "gemini-1.5-pro",              
    "gemini-flash-latest",
    "gemini-flash-lite-latest",
    "gemini-pro-latest"
]


_MODEL_FALLBACKS = {
    "gemini-1.5-flash": "gemini-flash-latest",
    "gemini-1.5-flash-8b": "gemini-flash-lite-latest",
    "gemini-1.5-pro": "gemini-pro-latest",
}

class GoogleLLM(BaseLLM):
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, model_name="gemini-2.0-flash"):
        
        self.logger = OpenGuardLogger.get_logger()
        load_dotenv()
        self.API_KEY = os.getenv("GEMINI_API_KEY")      
        
        if not self.API_KEY:
            self.logger.warning(
                        f"Missing GEMINI_API_KEY in environment variables."
                        f"Falling back to {model_name}.", 
                        extra={"module_tag": "AGENTGUARD-GOOGLELLM"}
                    )
            # raise ValueError("Missing GEMINI_API_KEY in environment variables.")
        # Check user-allowed model list (local validation)
        
        if model_name not in _AVAILABLE_GOOGLE_MODELS:
            raise ValueError(
                f"Model '{model_name}' is not allowed.\n"
                f"Allowed models: {_AVAILABLE_GOOGLE_MODELS}"
            )

        # Apply fallback if needed
        if model_name in _MODEL_FALLBACKS:
            self.logger.warning(f"[GoogleLLM] Model '{model_name}' is deprecated → using fallback '{_MODEL_FALLBACKS[model_name]}'")
            model_name = _MODEL_FALLBACKS[model_name]

        self.model_name = model_name

        # Validate model actually exists at Google
        self._validate_model_with_google()


    def _validate_model_with_google(self):
        models = self._list_models()
        canonical = f"models/{self.model_name}"

        entry = next((m for m in models if m["name"] == canonical), None)

        # If the model does NOT exist choose "gemini-flash-latest" as universal fallback
        if not entry:
            self.logger.warning(
                f"[GoogleLLM] Model '{self.model_name}' not found in Google API list. "
                f"Falling back to 'gemini-flash-latest'."
            )
            self.model_name = "gemini-flash-latest"
            return

        # Check generateContent support
        if "generateContent" not in entry.get("supportedGenerationMethods", []):
            raise ValueError(
                f"Model '{self.model_name}' does not support generateContent.\n"
                f"Supported: {entry.get('supportedGenerationMethods', [])}"
            )

    def _list_models(self):
        url = f"{self.BASE_URL}/models?key={self.API_KEY}"
        r = requests.get(url)
        r.raise_for_status()
        return r.json().get("models", [])

    def _google_completion(self, prompt):

        url = f"{self.BASE_URL}/models/{self.model_name}:generateContent"

        payload = {
            "contents": [
                {"parts": [{"text": prompt}]}
            ]
        }

        headers = {"Content-Type": "application/json"}

        r = requests.post(url, json=payload, params={"key": self.API_KEY}, headers=headers)
        r.raise_for_status()
        data = r.json()

        try:
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except:
            return json.dumps(data, indent=2)

    def llm_completion(self, prompt: str) -> str:
        return self._google_completion(prompt)
