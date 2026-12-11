"""A very small client for OpenAI-compatible chat APIs (Groq and Gemini).

Both providers have a free tier and accept the same request format, so
switching between them is an environment change, not a code change:

    GROQ_API_KEY     use Groq   (https://console.groq.com/keys)
    GEMINI_API_KEY   use Gemini (https://aistudio.google.com/apikey)
    AI_PROVIDER      optional, "groq" or "gemini", to force one
    LLM_MODEL        optional, to override the default model

Only the standard library is used.
"""

import json
import os
import urllib.request

TIMEOUT_SECONDS = 20

PROVIDERS = {
    "groq": {
        "key_env": "GROQ_API_KEY",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "openai/gpt-oss-120b",
    },
    "gemini": {
        "key_env": "GEMINI_API_KEY",
        "url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "model": "gemini-flash-latest",
    },
}


class LLMUnavailable(Exception):
    """No API key is configured, or the provider could not be reached."""


def active_provider() -> str | None:
    """The provider to use: the forced one, otherwise the first with a key."""
    forced = os.environ.get("AI_PROVIDER", "").strip().lower()
    if forced in PROVIDERS:
        return forced if os.environ.get(PROVIDERS[forced]["key_env"]) else None
    for name, preset in PROVIDERS.items():
        if os.environ.get(preset["key_env"]):
            return name
    return None


def chat(messages: list[dict], tools: list[dict]) -> dict:
    """Send the conversation so far and return the assistant's next message."""
    provider = active_provider()
    if provider is None:
        raise LLMUnavailable("no GROQ_API_KEY or GEMINI_API_KEY set")
    preset = PROVIDERS[provider]

    body = {
        "model": os.environ.get("LLM_MODEL") or preset["model"],
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0,
    }
    request = urllib.request.Request(
        preset["url"],
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {os.environ[preset['key_env']]}",
            "Content-Type": "application/json",
            # Some providers reject the default Python user agent.
            "User-Agent": "ScamShieldUK/0.1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            answer = json.loads(response.read().decode("utf-8"))
        return answer["choices"][0]["message"]
    except (OSError, ValueError, KeyError, IndexError) as error:
        # OSError covers timeouts, refused connections and HTTP errors such
        # as 429 (rate limited). The key is never included in the message.
        raise LLMUnavailable(f"{provider} request failed: {type(error).__name__}") from error
