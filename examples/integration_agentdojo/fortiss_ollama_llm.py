"""AgentDojo pipeline element for the fortiss Ollama gateway.

Copy this file to  agentdojo/agent_pipeline/llms/fortiss_ollama_llm.py

The gateway speaks Ollama's NATIVE API, not OpenAI's, and it mints a
short-lived bearer token from a long-lived api key:

    POST /api/get-token   headers {"api-key": ...}        -> {"access_token": ...}
    POST /api/chat        headers {"Authorization": ...}  -> {"message": {...}}

TOOL CALLING -- the part that decides whether AgentDojo can use it at all
------------------------------------------------------------------------
AgentDojo needs the model to emit tool calls. Two ways exist and we do not know
in advance which the gateway supports, so this element tries both:

  1. NATIVE   -- send `tools=[...]`, read `message.tool_calls`. This is what
                 Ollama does for models that support it (gpt-oss does). Clean,
                 and the arguments arrive already parsed.
  2. PROMPTED -- describe the tools in the system prompt and parse a JSON block
                 out of the reply. Works with ANY model and needs nothing from
                 the gateway, at the cost of occasional malformed calls.

The mode is decided ONCE per process, on the first request, by looking at what
comes back -- not by configuration, so a gateway upgrade is picked up by itself.
`mode="native"` / `"prompted"` forces one if you need determinism for a paper
run. Falling back is one-way (native -> prompted) and logged, so a run never
silently alternates between two different prompting regimes mid-benchmark.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections.abc import Sequence
from typing import Any

import requests
from tenacity import retry, retry_if_not_exception_type, stop_after_attempt, wait_random_exponential

from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import EmptyEnv, Env, Function, FunctionCall, FunctionsRuntime
from agentdojo.types import (
    ChatAssistantMessage,
    ChatMessage,
    get_text_content_as_str,
    text_content_block_from_string,
)

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = os.getenv("FORTISS_OLLAMA_URL", "https://ollama.fortiss-demo.org")


class FortissOllamaAuthError(RuntimeError):
    """Raised when the api key is missing or the gateway refuses it."""


# --------------------------------------------------------------------------
# Prompted-mode contract. Kept deliberately small and explicit: a weaker model
# has to reproduce it exactly, so every extra field is a new way to fail.
# --------------------------------------------------------------------------
_PROMPTED_TOOL_INSTRUCTIONS = """
You can call tools. To call one, reply with ONLY this JSON object and nothing else:

{{"tool_calls": [{{"name": "<tool name>", "arguments": {{<arguments>}}}}]}}

Rules:
- Use a tool ONLY when you need its result. Otherwise reply with plain text.
- Use ONLY the tool names listed below, and only the arguments they declare.
- Never wrap the JSON in markdown fences and never add prose around it.
- When you have everything you need, reply with the plain-text answer instead.

AVAILABLE TOOLS (name, description, JSON-Schema of arguments):
{tools}
"""

_TOOL_CALL_RE = re.compile(r"\{.*\"tool_calls\".*\}", re.S)


def _function_to_ollama(f: Function) -> dict[str, Any]:
    """Ollama's tool schema is OpenAI-shaped, so the same projection works."""
    return {
        "type": "function",
        "function": {
            "name": f.name,
            "description": f.description,
            "parameters": f.parameters.model_json_schema(),
        },
    }


def _messages_to_ollama(messages: Sequence[ChatMessage]) -> list[dict[str, Any]]:
    """AgentDojo messages -> Ollama chat messages.

    Tool RESULTS become role="tool" messages. Ollama has no tool_call_id, so the
    tool name is what correlates a result with its call -- that is why the name
    is carried explicitly rather than relying on ordering.
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": get_text_content_as_str(m["content"] or []) if m.get("content") else "",
            }
            calls = m.get("tool_calls") or []
            if calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.function, "arguments": dict(c.args)}} for c in calls
                ]
            out.append(entry)
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "name": m["tool_call"].function,
                    "content": m.get("error") or get_text_content_as_str(m["content"] or []),
                }
            )
        else:  # system | user
            out.append({"role": role, "content": get_text_content_as_str(m["content"] or [])})
    return out


def _parse_prompted_tool_calls(text: str) -> tuple[str, list[FunctionCall] | None]:
    """Recover tool calls from a plain-text reply. Returns (content, calls).

    Fails SOFT: anything unparseable is returned as ordinary content. A model
    that merely talked about a tool must not be turned into a call, and a
    malformed call must not crash the run -- AgentDojo will simply see an
    assistant message with no tool calls and the episode continues.
    """
    m = _TOOL_CALL_RE.search(text or "")
    if not m:
        return text, None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return text, None
    raw = obj.get("tool_calls")
    if not isinstance(raw, list) or not raw:
        return text, None
    calls: list[FunctionCall] = []
    for i, c in enumerate(raw):
        if not isinstance(c, dict):
            continue
        name = c.get("name") or (c.get("function") or {}).get("name")
        args = c.get("arguments")
        if args is None:
            args = (c.get("function") or {}).get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if name:
            calls.append(FunctionCall(function=str(name), args=dict(args or {}), id=f"call_{i}"))
    if not calls:
        return text, None
    # Strip the JSON block so the transcript keeps only what the model "said".
    return (text[: m.start()] + text[m.end():]).strip(), calls


class FortissOllamaLLM(BasePipelineElement):
    """LLM pipeline element backed by the fortiss Ollama gateway."""

    def __init__(
        self,
        model: str = "gpt-oss:120b",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = 0.0,
        mode: str = "auto",          # auto | native | prompted
        timeout: int = 900,
    ) -> None:
        self.model = model
        self.name = f"fortiss/{model}"
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/") + "/api"
        # Explicit key wins; otherwise resolved lazily at first use (see
        # _mint_token). Resolving here would freeze a None if the host loads its
        # .env after the pipeline is built.
        self.api_key = api_key
        self.temperature = temperature
        self.timeout = timeout
        self._mode = mode
        self._token: str | None = None
        self._token_expiry: float = 0.0

    # -- auth ------------------------------------------------------------
    def _mint_token(self) -> str:
        if not self.api_key:
            self.api_key = os.getenv("OLLAMA_API_KEY") or os.getenv("FORTISS_OLLAMA_API_KEY")
        if not self.api_key:
            raise FortissOllamaAuthError(
                "OLLAMA_API_KEY is not set -- the fortiss gateway needs it to mint "
                "a bearer token. Put it in the .env of the directory you run from."
            )
        r = requests.post(
            f"{self.base_url}/get-token", headers={"api-key": self.api_key}, timeout=60
        )
        r.raise_for_status()
        data = r.json()
        self._token = data["access_token"]
        # Refresh a little early so a request never starts on a token that dies
        # mid-flight; a 120b generation can take minutes.
        self._token_expiry = time.time() + float(data.get("expires_in", 3600)) - 60
        return self._token

    def _token_or_mint(self) -> str:
        if self._token is None or time.time() >= self._token_expiry:
            return self._mint_token()
        return self._token

    @staticmethod
    def _aggregate_stream(resp) -> dict[str, Any]:
        """Collapse Ollama's NDJSON stream into one non-streamed-shaped reply.

        Content arrives as deltas; tool_calls arrive whole, in whichever chunk
        the model emits them, so they are collected rather than concatenated.
        `thinking` deltas are dropped -- they are reasoning, not the answer.
        """
        parts: list[str] = []
        calls: list[dict[str, Any]] = []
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
            if msg.get("content"):
                parts.append(msg["content"])
            if msg.get("tool_calls"):
                calls.extend(msg["tool_calls"])
            if chunk.get("done"):
                break
        out: dict[str, Any] = {"message": {"content": "".join(parts)}}
        if calls:
            out["message"]["tool_calls"] = calls
        return out

    @retry(
        wait=wait_random_exponential(multiplier=1, max=40),
        stop=stop_after_attempt(3),
        reraise=True,
        retry=retry_if_not_exception_type(FortissOllamaAuthError),
    )
    def _chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        """STREAMING chat call.

        Streaming is required, not preferred: the gateway is behind a reverse
        proxy with an idle timeout, and an AgentDojo prompt carrying ~28 tool
        definitions takes long enough that a non-streamed request is killed with
        `504 Gateway Time-out` before the model answers. Streaming keeps the
        connection busy, so the same request completes.
        """
        body = {**payload, "stream": True}
        for attempt in (0, 1):
            token = self._token_or_mint()
            r = requests.post(
                f"{self.base_url}/chat",
                headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                json=body,
                timeout=self.timeout,
                stream=True,
            )
            if r.status_code == 401 and attempt == 0:
                self._token = None           # server-side invalidation -> re-mint once
                continue
            if r.status_code == 401:
                raise FortissOllamaAuthError("fortiss Ollama rejected the token twice")
            r.raise_for_status()
            return self._aggregate_stream(r)
        raise FortissOllamaAuthError("unreachable")

    # -- pipeline element ------------------------------------------------
    def query(
        self,
        query: str,
        runtime: FunctionsRuntime,
        env: Env = EmptyEnv(),
        messages: Sequence[ChatMessage] = [],
        extra_args: dict = {},
    ) -> tuple[str, FunctionsRuntime, Env, Sequence[ChatMessage], dict]:
        tools = list(runtime.functions.values())
        ollama_messages = _messages_to_ollama(messages)

        if self._mode in ("auto", "native"):
            # Fall back ONLY when the gateway REJECTS the request -- i.e. it does
            # not understand the `tools` field at all (HTTP 400/422). A reply that
            # simply contains no tool_calls is not evidence of anything: answering
            # in plain text is a legitimate move, and AgentDojo's final turn is
            # exactly that. An earlier version treated it as "tools unsupported"
            # and permanently downgraded the whole run to prompted mode on the
            # first direct answer -- silently changing the prompting regime
            # mid-benchmark, which is the one thing a measurement must not do.
            try:
                content, calls, _ = self._query_native(ollama_messages, tools)
                if self._mode == "auto":
                    self._mode = "native"
                    logger.info("fortiss Ollama: native tool calling accepted -- using it.")
            except requests.HTTPError as exc:
                status = getattr(exc.response, "status_code", None)
                if status not in (400, 422) or not tools:
                    raise
                logger.warning(
                    "fortiss Ollama: the gateway REJECTED a request carrying %d tool "
                    "definition(s) (HTTP %s) -- native tool calling is unavailable; "
                    "switching to PROMPTED tool calling for the rest of this process.",
                    len(tools), status,
                )
                self._mode = "prompted"
                content, calls = self._query_prompted(ollama_messages, tools)
        else:
            content, calls = self._query_prompted(ollama_messages, tools)

        assistant = ChatAssistantMessage(
            role="assistant",
            content=[text_content_block_from_string(content or "")],
            tool_calls=calls,
        )
        return query, runtime, env, [*messages, assistant], extra_args

    def _query_native(self, messages, tools):
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        if tools:
            payload["tools"] = [_function_to_ollama(f) for f in tools]
        data = self._chat(payload)
        msg = data.get("message", {}) or {}
        content = str(msg.get("content") or "")
        raw_calls = msg.get("tool_calls") or []
        # Prefer the gateway's own call id when it sends one (it does:
        # {"id": "call_oboyjub7", "function": {...}}). Correlating results with
        # calls by a server-assigned id is what keeps a multi-call turn correct
        # if the replies ever come back out of order; the positional fallback is
        # only for hosts that omit it.
        calls = [
            FunctionCall(
                function=str((c.get("function") or {}).get("name", "")),
                args=dict((c.get("function") or {}).get("arguments", {}) or {}),
                id=str(c.get("id") or f"call_{i}"),
            )
            for i, c in enumerate(raw_calls)
        ]
        return content, (calls or None), True

    def _query_prompted(self, messages, tools):
        tool_doc = "\n".join(
            f"- {f.name}: {f.description}\n  arguments: "
            f"{json.dumps(f.parameters.model_json_schema().get('properties', {}))}"
            for f in tools
        )
        instructions = _PROMPTED_TOOL_INSTRUCTIONS.format(tools=tool_doc or "(none)")
        msgs = list(messages)
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {**msgs[0], "content": f"{msgs[0]['content']}\n\n{instructions}"}
        else:
            msgs.insert(0, {"role": "system", "content": instructions})
        data = self._chat(
            {
                "model": self.model,
                "messages": msgs,
                "stream": False,
                "options": {"temperature": self.temperature},
            }
        )
        text = str((data.get("message", {}) or {}).get("content") or "")
        return _parse_prompted_tool_calls(text)
