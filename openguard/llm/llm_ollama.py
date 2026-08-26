import json
import requests
import logging
from dotenv import load_dotenv
import os
import time
from ..llm.llm_base import BaseLLM
from ..utils.logging import OpenGuardLogger

# Load API key from .env.
#
# Read LAZILY (see _api_key below), never captured at import time. The module is
# imported through the AgentGuard -> OpenGuardCore chain, which can happen before
# the host has loaded its own .env or before the process cwd is where the .env
# lives. A key captured at import is then None for the whole run with no way to
# recover, and the failure surfaces much later as "OLLAMA_API_KEY is not set"
# even though the variable IS set. Reading it at call time also means an inline
# `set OLLAMA_API_KEY=...` works regardless of import order.
load_dotenv()


def _api_key() -> str | None:
    key = os.getenv("OLLAMA_API_KEY") or os.getenv("FORTISS_OLLAMA_API_KEY")
    if not key:
        load_dotenv()          # a .env may have appeared / cwd may have changed
        key = os.getenv("OLLAMA_API_KEY") or os.getenv("FORTISS_OLLAMA_API_KEY")
    return key

_available_models = [
    'qwen3.5:122b',
    'gpt-oss:120b',
    'llama3.3:latest',
    'deepseek-r1:32b',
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
        # The list below is a convenience hint, not a contract: the gateway adds
        # and removes models independently of this file. Refusing an unlisted
        # model made a server-side addition look like a client bug, so this only
        # warns now -- an unknown model still fails loudly at the first call,
        # with the server's own error.
        if model_name not in _available_models:
            OpenGuardLogger.get_logger().warning(
                "Model '%s' is not in the known fortiss model list %s -- using it "
                "anyway; the gateway is the authority.",
                model_name, _available_models,
                extra={"module_tag": "AGENTGUARD-OLLAMA"},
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
        key = _api_key()
        if not key:
            raise RuntimeError(
                "OLLAMA_API_KEY is not set. Put it in the .env file of the "
                "directory the run is started from (for AgentDojo that is "
                "agentdojo/src/.env), or set it in the shell. fortiss Ollama "
                "needs it to mint the short-lived bearer token."
            )
        url = f"{self.base_url}/get-token"
        headers = {"api-key": key}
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
    @staticmethod
    def _aggregate_stream(resp) -> dict:
        """Collapse an NDJSON stream into the same shape a non-streamed reply has.

        Ollama streams one JSON object per line; the last carries done=true.
        `thinking` deltas are dropped for the same reason the non-streamed path
        drops the field: the callers parse the reply AS JSON.
        """
        parts: list = []
        thinking: list = []
        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except (ValueError, TypeError):
                continue
            if chunk.get("error"):
                raise RuntimeError(f"fortiss Ollama error: {chunk['error']}")
            msg = chunk.get("message") or {}
            piece = msg.get("content") or chunk.get("response") or ""
            if piece:
                parts.append(piece)
            # Collected separately, NOT concatenated into content: reasoning
            # models (qwen3.5) may put their entire useful output here while
            # `content` stays empty. _content_of falls back to it only then.
            tpiece = msg.get("thinking") or ""
            if tpiece:
                thinking.append(tpiece)
            if chunk.get("done"):
                break
        return {"message": {"content": "".join(parts),
                            "thinking": "".join(thinking)}}

    def _post(self, path: str, payload: dict, timeout: int = 900):
        """POST with a bearer token, STREAMING, refreshing ONCE on 401.

        Streaming is not a preference, it is what makes long prompts work at all.
        The fortiss gateway sits behind a reverse proxy with its own idle
        timeout, and a non-streamed generation sends nothing until the whole
        answer is ready -- so the proxy kills the connection and the client sees
        `504 Gateway Time-out`. Observed on the very first decomposer call, whose
        prompt is ~20x the size of the trivial probe request. With stream=true
        tokens arrive continuously, the connection is never idle, and the same
        request completes.

        The 401 retry is separate: a token can be invalidated server-side, and
        that is the only authoritative signal that it is dead.
        """
        body = {**payload, "stream": True}
        # 5xx retry: a 504 here almost always means the model is (re)loading
        # -- a num_ctx change forces Ollama to reload the model, and a 122B
        # load takes longer than the reverse proxy's timeout. The load
        # continues server-side, so a retry after a pause hits a warm model.
        # Without this, one transient 504 aborts an entire benchmark sweep.
        backoffs = [15, 30, 60]
        refreshed = False
        attempt = 0
        while True:
            token = self._ensure_token()
            resp = requests.post(
                f"{self.base_url}{path}",
                json=body,
                headers={"Authorization": f"Bearer {token}",
                         "Content-Type": "application/json"},
                timeout=timeout,
                stream=True,
            )
            if resp.status_code == 401 and not refreshed:
                self.token = None          # force a fresh mint, then retry once
                refreshed = True
                continue
            if resp.status_code in (502, 503, 504) and attempt < len(backoffs):
                pause = backoffs[attempt]
                attempt += 1
                OpenGuardLogger.get_logger().warning(
                    "fortiss Ollama: HTTP %d from %s (model likely loading) -- "
                    "retry %d/%d in %ds.",
                    resp.status_code, path, attempt, len(backoffs), pause,
                    extra={"module_tag": "AGENTGUARD-OLLAMA"},
                )
                time.sleep(pause)
                continue
            resp.raise_for_status()
            return self._aggregate_stream(resp)

    @staticmethod
    def _content_of(data) -> str:
        """Pull the assistant text out of either API shape.

        /api/chat  -> {"message": {"content": ..., "thinking": ...}}
        /api/generate -> {"response": ...}   (or a list of streamed chunks)
        `thinking` is deliberately IGNORED: reasoning models emit it separately,
        and letting it through corrupts every downstream JSON parse (the
        decomposer, the constraint extractor and the judge all expect the reply
        to BE a JSON object).
        """
        if isinstance(data, list):
            return "".join(
                (c.get("message", {}) or {}).get("content", "") or c.get("response", "")
                for c in data
            ).strip()
        msg = data.get("message")
        if isinstance(msg, dict):
            content = str(msg.get("content") or "").strip()
            if content:
                return content
            # Reasoning models can spend the whole reply in `thinking` and
            # leave `content` empty; the callers' JSON extractors search the
            # text for an object, so handing them the thinking text recovers
            # the reply instead of failing with "no JSON object found".
            thinking = str(msg.get("thinking") or "").strip()
            if thinking:
                OpenGuardLogger.get_logger().warning(
                    "fortiss Ollama: model returned empty content but %d chars "
                    "of thinking -- using the thinking text as the reply. "
                    "Consider a non-reasoning guard model.",
                    len(thinking), extra={"module_tag": "AGENTGUARD-OLLAMA"},
                )
                return thinking
            return ""
        return str(data.get("response", "") or "").strip()

    def _ollama_completion(self, prompt: str, max_tokens: int = 1024) -> str:
        """Single-turn completion over the fortiss gateway.

        Uses /api/chat -- the endpoint the fortiss docs document and the only one
        guaranteed to be proxied. /api/generate is kept as a fallback for a plain
        Ollama host, which supports it. Non-streaming: AgentGuard needs the whole
        reply before it can parse it.
        """
        chat_payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            # think=False: reasoning models (qwen3) otherwise burn the token
            # budget on a thinking channel and return empty content. Ollama
            # ignores the field for models without a thinking mode.
            "think": False,
            # num_ctx: Ollama defaults to 2048/4096 whatever the model
            # supports; decomposer prompts carry the full catalogs and MUST
            # not be silently truncated.
            "options": {"num_predict": max(max_tokens, 2048),
                        "num_ctx": 32768},
        }
        try:
            return self._content_of(self._post("/chat", chat_payload))
        except requests.HTTPError as exc:
            status = getattr(exc.response, "status_code", None)
            if status not in (404, 405):          # endpoint missing -> try the other
                raise
            OpenGuardLogger.get_logger().warning(
                "fortiss Ollama: /api/chat returned %s, falling back to "
                "/api/generate.", status, extra={"module_tag": "AGENTGUARD-OLLAMA"},
            )
        gen_payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_predict": max(max_tokens, 2048),
                        "num_ctx": 32768},
        }
        return self._content_of(self._post("/generate", gen_payload))


    # ---------------------------
    # Public interface
    # ---------------------------
    def llm_completion(self, prompt: str) -> str:
        # logger.info(f"Invoking [OllamaLLM/{self.model_name}] at {self.base_url}")
        return self._ollama_completion(prompt)
