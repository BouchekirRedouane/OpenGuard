import json
import requests
from dotenv import load_dotenv
import os
from ..llm.llm_base import BaseLLM
from ..utils.logging import OpenGuardLogger


# Current + legacy Claude model IDs (use the bare alias; do NOT add date suffixes).
_AVAILABLE_CLAUDE_MODELS = [
    # Current
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-haiku-4-5",
    # Legacy (still active)
    "claude-opus-4-5",
    "claude-opus-4-1",
    "claude-sonnet-4-5",
    "claude-sonnet-4-0",
    "claude-opus-4-0",
]

# Retired / deprecated -> drop-in replacement.
_MODEL_FALLBACKS = {
    "claude-3-7-sonnet-20250219": "claude-sonnet-4-6",
    "claude-3-5-sonnet-20241022": "claude-sonnet-4-6",
    "claude-3-5-sonnet-20240620": "claude-sonnet-4-6",
    "claude-3-5-haiku-20241022": "claude-haiku-4-5",
    "claude-3-opus-20240229": "claude-opus-4-8",
    "claude-3-haiku-20240307": "claude-haiku-4-5",
}

_UNIVERSAL_FALLBACK = "claude-opus-4-8"


class ClaudeLLM(BaseLLM):
    BASE_URL = "https://api.anthropic.com/v1"
    ANTHROPIC_VERSION = "2023-06-01"

    def __init__(self, model_name="claude-opus-4-8", max_tokens=4096):
        self.logger = OpenGuardLogger.get_logger()
        load_dotenv()
        self.API_KEY = os.getenv("ANTHROPIC_API_KEY")
        self.max_tokens = max_tokens

        if not self.API_KEY:
            self.logger.warning(
                f"Missing ANTHROPIC_API_KEY in environment variables. "
                f"Proceeding with model '{model_name}' (calls will fail until set).",
                extra={"module_tag": "AGENTGUARD-CLAUDELLM"},
            )

        # Apply fallback for retired/deprecated ids.
        if model_name in _MODEL_FALLBACKS:
            self.logger.warning(
                f"[ClaudeLLM] Model '{model_name}' is retired/deprecated -> "
                f"using fallback '{_MODEL_FALLBACKS[model_name]}'"
            )
            model_name = _MODEL_FALLBACKS[model_name]

        # User-allowed model list (local validation).
        if model_name not in _AVAILABLE_CLAUDE_MODELS:
            raise ValueError(
                f"Model '{model_name}' is not allowed.\n"
                f"Allowed models: {_AVAILABLE_CLAUDE_MODELS}"
            )

        self.model_name = model_name

        # Validate the model actually exists at Anthropic (only if we have a key).
        if self.API_KEY:
            self._validate_model_with_anthropic()

    def _headers(self):
        return {
            "x-api-key": self.API_KEY,
            "anthropic-version": self.ANTHROPIC_VERSION,
            "content-type": "application/json",
        }

    def _list_models(self):
        url = f"{self.BASE_URL}/models?limit=1000"
        r = requests.get(url, headers=self._headers())
        r.raise_for_status()
        return r.json().get("data", [])

    def _validate_model_with_anthropic(self):
        try:
            models = self._list_models()
        except requests.RequestException as e:
            # Don't hard-fail init on a transient list error; warn and continue.
            self.logger.warning(
                f"[ClaudeLLM] Could not list models ({e}); skipping validation.",
                extra={"module_tag": "AGENTGUARD-CLAUDELLM"},
            )
            return

        available_ids = {m.get("id") for m in models}
        if self.model_name not in available_ids:
            self.logger.warning(
                f"[ClaudeLLM] Model '{self.model_name}' not found in Anthropic API list. "
                f"Falling back to '{_UNIVERSAL_FALLBACK}'."
            )
            self.model_name = _UNIVERSAL_FALLBACK

    def _claude_completion(self, prompt):
        url = f"{self.BASE_URL}/messages"

        payload = {
            "model": self.model_name,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        }

        r = requests.post(url, json=payload, headers=self._headers())
        r.raise_for_status()
        data = r.json()

        # content is a list of blocks; concatenate the text blocks (robust against
        # any non-text blocks). Falls back to dumping the raw payload on shape change.
        try:
            parts = [b.get("text", "") for b in data.get("content", []) if b.get("type") == "text"]
            text = "".join(parts).strip()
            return text if text else json.dumps(data, indent=2)
        except Exception:
            return json.dumps(data, indent=2)

    def llm_completion(self, prompt: str) -> str:
        return self._claude_completion(prompt)