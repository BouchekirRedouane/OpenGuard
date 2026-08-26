from __future__ import annotations

import json
import os

import requests
from dotenv import load_dotenv

from ..llm.llm_base import BaseLLM
from ..utils.logging import OpenGuardLogger


class OpenRouterLLM(BaseLLM):
    """OpenRouter backend (OpenAI-compatible chat-completions API).

    OpenRouter proxies many providers behind one key/endpoint, so model ids are
    NAMESPACED, e.g.:
        anthropic/claude-sonnet-4.5
        openai/gpt-4o-mini
        google/gemini-2.5-pro
        meta-llama/llama-3.3-70b-instruct

    Requires OPENROUTER_API_KEY in the environment (or a .env file). Optional:
    OPENROUTER_SITE_URL (sent as HTTP-Referer for OpenRouter's attribution).

    Used for AgentGuard's internal LLM work -- intent decomposition, CoVe,
    constraint extraction, policy repair, and the delegated-mode deputy judge --
    so switching the backend swaps ALL of them at once.
    """

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model_name: str = "anthropic/claude-sonnet-4.5",
        max_tokens: int = 4096,
        temperature: float = 0.0,
        timeout: int = 120,
        site_url: str | None = None,
        app_name: str = "OpenGuard",
    ):
        self.logger = OpenGuardLogger.get_logger()
        load_dotenv()
        self.API_KEY = os.getenv("OPENROUTER_API_KEY")
        self.model_name = model_name
        self.max_tokens = max_tokens
        # Deterministic by default: policy/intent generation should not wander.
        self.temperature = temperature
        self.timeout = timeout
        self.site_url = site_url or os.getenv("OPENROUTER_SITE_URL", "")
        self.app_name = app_name

        if not self.API_KEY:
            self.logger.warning(
                "Missing OPENROUTER_API_KEY in environment. Proceeding with model "
                "'%s' (calls will fail until the key is set).",
                self.model_name,
                extra={"module_tag": "AGENTGUARD-OPENROUTERLLM"},
            )
        else:
            self.logger.info(
                "OpenRouterLLM initialised (model='%s')",
                self.model_name,
                extra={"module_tag": "AGENTGUARD-OPENROUTERLLM"},
            )

    def _headers(self) -> dict:
        h = {
            "Authorization": f"Bearer {self.API_KEY}",
            "Content-Type": "application/json",
        }
        # Optional attribution headers (OpenRouter rankings); omitted when unset.
        if self.site_url:
            h["HTTP-Referer"] = self.site_url
        if self.app_name:
            h["X-Title"] = self.app_name
        return h

    def _openrouter_completion(self, prompt: str) -> str:
        url = f"{self.BASE_URL}/chat/completions"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }

        r = requests.post(
            url, json=payload, headers=self._headers(), timeout=self.timeout
        )
        # Surface the API error BODY -- a bare raise_for_status() hides the reason
        # (bad model id, no credit, rate limit), which is painful to debug.
        if not r.ok:
            raise RuntimeError(f"OpenRouter API {r.status_code}: {r.text}")

        data = r.json()
        # OpenRouter can also return {"error": {...}} with HTTP 200.
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError(f"OpenRouter API error: {json.dumps(data['error'])}")
        try:
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            if not txt:
                # Thinking models (gemini-2.5-*, o-series, ...) can return an
                # EMPTY `content` with the answer sitting in `reasoning` /
                # `reasoning_details`. Returning "" there makes the decomposer
                # raise "no JSON object found" and kill the whole run, so fall
                # back to the reasoning channel before giving up.
                txt = (msg.get("reasoning") or "").strip()
            if not txt:
                rd = msg.get("reasoning_details") or []
                if isinstance(rd, list):
                    txt = "\n".join(
                        str(d.get("text") or d.get("summary") or "")
                        for d in rd if isinstance(d, dict)
                    ).strip()
            return txt
        except (KeyError, IndexError, TypeError):
            # Shape changed -> return the raw payload rather than crashing; the
            # callers (decomposer / judge) already fail closed on unparseable text.
            return json.dumps(data, indent=2)

    def llm_completion(self, prompt: str) -> str:
        return self._openrouter_completion(prompt)
