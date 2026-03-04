"""OpenAI-compatible HTTP client for local LLMs."""

import json
import urllib.request


def discover_models(base_url):
    """List available models from the endpoint."""
    url = f"{base_url}/models"
    req = urllib.request.Request(url, headers={"User-Agent": "twopass/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return [m["id"] for m in data.get("data", [])]
    except Exception as e:
        print(f"Could not reach {url}: {e}")
        return []


def chat(base_url, model, messages, temperature=0.1, max_tokens=4096):
    """Send a chat completion request. Returns the response text."""
    url = f"{base_url}/chat/completions"
    payload = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if model:
        payload["model"] = model

    body = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "twopass/0.1",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode())
            return data["choices"][0]["message"]["content"]
    except urllib.error.URLError as e:
        raise ConnectionError(f"LLM endpoint unreachable at {base_url}: {e}")
    except (KeyError, IndexError):
        raise ValueError("Unexpected response format from LLM endpoint")
