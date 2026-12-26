"""LLM layer with three backends (ENGINE_BACKEND):

  gemini (default, FREE tier) - Google's Gemini API; needs a free key in GEMINI_API_KEY.
  ollama (FREE)               - a model running on your own computer via Ollama (ollama.com).
  claude (paid)               - the Claude API.

`structured()` sends a prompt (plus optional pictures) and returns a reply validated
against a Pydantic model.
"""
import base64
import os
import threading
import time

import requests

BACKEND = os.environ.get("ENGINE_BACKEND", "gemini").lower()

# --- Gemini settings
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_URL = os.environ.get("GEMINI_URL", "https://generativelanguage.googleapis.com")
# Free-tier keys have per-minute request limits; space calls out and retry on 429.
GEMINI_MIN_GAP = float(os.environ.get("GEMINI_MIN_GAP", "4"))

# --- local (Ollama) settings
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("ENGINE_LOCAL_MODEL", "qwen3:8b")
NUM_CTX = int(os.environ.get("ENGINE_NUM_CTX", "16384"))

# --- Claude settings
CLAUDE_MODEL = os.environ.get("ENGINE_MODEL", "claude-opus-5-5")

# A local model has a much smaller context window, so prompts are trimmed to fit.
SMALL_CONTEXT = BACKEND == "ollama"
# The default local model can't see pictures, so they're skipped there.
SUPPORTS_IMAGES = BACKEND != "ollama"


class LLMError(RuntimeError):
    pass


def name() -> str:
    return {
        "gemini": f"{GEMINI_MODEL} (Gemini free tier)",
        "ollama": f"{LOCAL_MODEL} (local, free)",
    }.get(BACKEND, f"{CLAUDE_MODEL} (Claude API)")


def structured(system: str, prompt: str, schema, effort: str = "medium", images=None):
    """One call whose reply is validated against `schema`. `images` = [(mime_type, bytes)]."""
    images = list(images or []) if SUPPORTS_IMAGES else []
    if BACKEND == "claude":
        return _claude_structured(system, prompt, schema, effort, images)
    if BACKEND == "ollama":
        return _ollama_structured(system, prompt, schema, effort)
    return _gemini_structured(system, prompt, schema, effort, images)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


# ------------------------------------------------------------------ Gemini ---

_gemini_lock = threading.Lock()
_gemini_last = [0.0]


def _inline_refs(schema: dict) -> dict:
    """Pydantic emits $defs/$ref; inline them so the schema is flat and widely accepted."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)


def _gemini_structured(system, prompt, schema, effort, images):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise LLMError(
            "No GEMINI_API_KEY set. Get a free key at https://aistudio.google.com/apikey "
            "and add it as a secret named GEMINI_API_KEY."
        )
    parts = [{"inline_data": {"mime_type": m, "data": _b64(d)}} for m, d in images]
    parts.append({"text": prompt})
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseFormat": {"text": {"mimeType": "APPLICATION_JSON",
                                        "schema": _inline_refs(schema.model_json_schema())}},
            "thinkingConfig": {"thinkingLevel": {"low": "low", "high": "high"}.get(effort, "medium")},
        },
    }
    url = f"{GEMINI_URL}/v1beta/models/{GEMINI_MODEL}:generateContent"
    last_err = None
    for attempt in range(6):
        with _gemini_lock:  # keep under the free tier's requests-per-minute limit
            wait = _gemini_last[0] + GEMINI_MIN_GAP - time.time()
            if wait > 0:
                time.sleep(wait)
            _gemini_last[0] = time.time()
        try:
            r = requests.post(url, json=body, timeout=600,
                              headers={"x-goog-api-key": key, "Content-Type": "application/json"})
        except requests.RequestException as e:
            last_err = f"network error: {e.__class__.__name__}"
            time.sleep(5 * (attempt + 1))
            continue
        if r.status_code in (429, 500, 503):
            last_err = f"Gemini {r.status_code} (rate limit or busy)"
            if r.status_code == 429 and "per day" in r.text.lower():
                raise LLMError("Gemini free-tier daily limit reached. It resets at midnight Pacific time.")
            time.sleep(min(60, 10 * (attempt + 1)))
            continue
        if r.status_code != 200:
            raise LLMError(f"Gemini error {r.status_code}: {r.text[:400]}")
        data = r.json()
        cand = (data.get("candidates") or [{}])[0]
        out_parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in out_parts if not p.get("thought"))
        if not text:
            reason = cand.get("finishReason") or (data.get("promptFeedback") or {}).get("blockReason")
            raise LLMError(f"Gemini returned no answer ({reason}).")
        try:
            return schema.model_validate_json(text)
        except Exception as e:
            last_err = f"invalid JSON from model: {e}"
    raise LLMError(f"Gemini failed after retries: {last_err}")


# ------------------------------------------------------------------ Ollama ---


def _ollama_structured(system, prompt, schema, effort):
    body = {
        "model": LOCAL_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt + "\n\nReply with JSON only."},
        ],
        "format": schema.model_json_schema(),
        "stream": False,
        "options": {"num_ctx": NUM_CTX, "temperature": 0.7 if effort == "high" else 0.3},
    }
    if "qwen3" in LOCAL_MODEL:
        body["think"] = effort == "high"
    last_err = None
    for _ in range(2):
        try:
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=body, timeout=1800)
        except requests.ConnectionError:
            raise LLMError(
                "Can't reach Ollama. Install it from https://ollama.com, then run "
                f"`ollama pull {LOCAL_MODEL}` and make sure the Ollama app is running."
            )
        if r.status_code == 404:
            raise LLMError(f"Model not downloaded yet. Run: ollama pull {LOCAL_MODEL}")
        if r.status_code != 200:
            raise LLMError(f"Ollama error {r.status_code}: {r.text[:300]}")
        content = r.json().get("message", {}).get("content", "")
        try:
            return schema.model_validate_json(content)
        except Exception as e:
            last_err = e
    raise LLMError(f"Local model returned invalid output: {last_err}")


# ------------------------------------------------------------------ Claude ---

_client = None
FALLBACK = dict(betas=["server-side-fallback-2026-07-01"], fallbacks="default")


def _claude():
    global _client
    if _client is None:
        import anthropic

        _client = anthropic.Anthropic()  # ANTHROPIC_API_KEY or `ant auth login`
    return _client


def _claude_structured(system, prompt, schema, effort, images):
    content = [{"type": "image", "source": {"type": "base64", "media_type": m, "data": _b64(d)}}
               for m, d in images]
    content.append({"type": "text", "text": prompt})
    resp = _claude().beta.messages.parse(
        model=CLAUDE_MODEL,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": content}],
        output_format=schema,
        output_config={"effort": effort},
        **FALLBACK,
    )
    if resp.stop_reason == "refusal":
        raise LLMError("Claude declined this request.")
    if resp.stop_reason == "max_tokens":
        raise LLMError("Response was cut off (max_tokens).")
    if resp.parsed_output is None:
        raise LLMError("No structured output returned.")
    return resp.parsed_output
