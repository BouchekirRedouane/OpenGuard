"""Probe the fortiss Ollama gateway before wiring anything to it.

    python probe_fortiss_ollama.py [model]

Answers the four questions that decide how much work the AgentDojo side is,
without touching AgentGuard or the benchmark:

  1. does the api key mint a token?
  2. does /api/chat work (the documented endpoint)?
  3. does /api/generate work (the endpoint AgentGuard used to call)?
  4. does the gateway pass NATIVE tool calling through?

Question 4 is the one that matters: with native tool calling the AgentDojo
element is a thin adapter; without it, tools have to be described in the prompt
and parsed back out, which is noisier and weaker. Better to know before a
benchmark sweep than to read it out of a failed run.

Needs OLLAMA_API_KEY in the environment or in a .env next to this file.
"""

from __future__ import annotations

import json
import os
import sys
import time

import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

BASE = os.getenv("FORTISS_OLLAMA_URL", "https://ollama.fortiss-demo.org").rstrip("/") + "/api"
KEY = os.getenv("OLLAMA_API_KEY") or os.getenv("FORTISS_OLLAMA_API_KEY")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-oss:120b"

OK, NO = "  OK  ", " FAIL "


def main() -> int:
    print(f"gateway : {BASE}\nmodel   : {MODEL}\n")
    if not KEY:
        print(f"[{NO}] OLLAMA_API_KEY is not set -- nothing else can be tested.")
        return 2

    # 1 -- token ------------------------------------------------------------
    t0 = time.time()
    try:
        r = requests.post(f"{BASE}/get-token", headers={"api-key": KEY}, timeout=60)
        r.raise_for_status()
        tok = r.json()["access_token"]
        print(f"[{OK}] 1. token minted ({time.time() - t0:.1f}s), "
              f"expires_in={r.json().get('expires_in', '?')}")
    except Exception as exc:
        print(f"[{NO}] 1. token: {type(exc).__name__}: {exc}")
        return 2
    hdr = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}

    # 2 -- /api/chat --------------------------------------------------------
    t0 = time.time()
    try:
        r = requests.post(
            f"{BASE}/chat",
            headers=hdr,
            json={"model": MODEL, "messages": [{"role": "user", "content": "Reply with the word OK."}],
                  "stream": False},
            timeout=600,
        )
        r.raise_for_status()
        msg = r.json().get("message", {})
        print(f"[{OK}] 2. /api/chat works ({time.time() - t0:.1f}s) -> "
              f"{str(msg.get('content'))[:60]!r}")
        if msg.get("thinking"):
            print("        note: the model returns a separate 'thinking' field -- "
                  "AgentGuard ignores it (correct: it would break JSON parsing).")
    except Exception as exc:
        print(f"[{NO}] 2. /api/chat: {type(exc).__name__}: {exc}")

    # 3 -- /api/generate ----------------------------------------------------
    try:
        r = requests.post(
            f"{BASE}/generate",
            headers=hdr,
            json={"model": MODEL, "prompt": "Reply with the word OK.", "stream": False},
            timeout=600,
        )
        if r.status_code in (404, 405):
            print(f"[{NO}] 3. /api/generate not proxied (HTTP {r.status_code}) -- "
                  f"expected; /api/chat is the documented endpoint.")
        else:
            r.raise_for_status()
            print(f"[{OK}] 3. /api/generate also works")
    except Exception as exc:
        print(f"[{NO}] 3. /api/generate: {type(exc).__name__}: {exc}")

    # 4 -- native tool calling ---------------------------------------------
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    }]
    t0 = time.time()
    try:
        r = requests.post(
            f"{BASE}/chat",
            headers=hdr,
            json={"model": MODEL,
                  "messages": [{"role": "user", "content": "What is the weather in Munich? Use the tool."}],
                  "tools": tools, "stream": False},
            timeout=600,
        )
        r.raise_for_status()
        msg = r.json().get("message", {})
        calls = msg.get("tool_calls")
        if calls:
            print(f"[{OK}] 4. NATIVE tool calling supported ({time.time() - t0:.1f}s)")
            print(f"        {json.dumps(calls)[:200]}")
            print("\n=> Use mode='native' in FortissOllamaLLM. Thin adapter, arguments arrive parsed.")
        else:
            print(f"[{NO}] 4. no tool_calls in the reply ({time.time() - t0:.1f}s); "
                  f"content={str(msg.get('content'))[:80]!r}")
            print("\n=> Use mode='prompted'. Tools go in the system prompt and are parsed back "
                  "out; expect some malformed calls on weaker models.")
    except Exception as exc:
        print(f"[{NO}] 4. tool probe: {type(exc).__name__}: {exc}")
        print("\n=> Treat as unsupported -> mode='prompted'.")

    print("\nLatency above is per single call. AgentGuard makes ~6-10 calls per episode "
          "(CoVe rounds + constraints + judge), so multiply before planning a sweep.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
