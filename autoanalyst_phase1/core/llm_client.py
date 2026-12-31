"""
llm_client.py — Universal LLM Client supporting Groq, OpenRouter, and OpenAI.
Automatically detects provider by API key prefix or explicit configuration.
Dynamically discovers live, authorized models on the provider so decommissioned
or unavailable models are automatically avoided.
"""

import os
import re
import json
import time
from dotenv import load_dotenv
from openai import OpenAI

# Locate .env right next to this file
ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(dotenv_path=ENV_PATH, override=True)

# Cache for dynamic model discovery
_LIVE_MODELS_CACHE = {}


def _collect_api_keys() -> list[str]:
    """
    Collects one or more API keys from .env in priority order.
    Supports comma-separated keys in OPENROUTER_API_KEY / GROQ_API_KEYS
    as well as numbered backup keys (GROQ_API_KEY_1 to _10, OPENROUTER_API_KEY_1 to _10).
    """
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    raw_vars = [
        os.getenv("OPENROUTER_API_KEY", ""),
        os.getenv("GROQ_API_KEYS", ""),
        os.getenv("GROQ_API_KEY", ""),
        *(os.getenv(f"GROQ_API_KEY_{i}", "") for i in range(1, 11)),
        *(os.getenv(f"OPENROUTER_API_KEY_{i}", "") for i in range(1, 11)),
    ]
    keys = []
    seen = set()
    for raw in raw_vars:
        for part in raw.split(","):
            k = part.strip()
            if k and "your_" not in k.lower() and k not in seen:
                seen.add(k)
                keys.append(k)
    if not keys:
        raise ValueError(
            "API key not set. Please add OPENROUTER_API_KEY (or GROQ_API_KEYS) to your .env file."
        )
    return keys


def _detect_provider_config(api_key: str | None = None):
    """
    Dynamically re-reads .env on demand and returns:
    (provider_name, base_url, models_to_try, api_key)
    """
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    if not api_key:
        api_key = _collect_api_keys()[0]
    env_base_url = os.getenv("OPENROUTER_BASE_URL", "").strip()
    env_model = os.getenv("OPENROUTER_MODEL", "").strip()

    # The key's own prefix decides the provider. The .env URL and model only apply to keys of
    # the provider they belong to, so Groq and OpenRouter keys can back each other up.
    if api_key.startswith("gsk_") and "groq.com" not in env_base_url:
        env_base_url = env_model = ""
    elif api_key.startswith("sk-or-") and "openrouter.ai" not in env_base_url:
        env_base_url = env_model = ""
    if api_key.startswith("gsk_") or ("groq.com" in env_base_url and not api_key.startswith("sk-or-")):
        provider = "Groq"
        base_url = env_base_url if env_base_url else "https://api.groq.com/openai/v1"
        primary_model = env_model if env_model else "llama-3.3-70b-versatile"
        fallbacks = [
            primary_model,
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
            "llama-3.1-8b-instant",
            "gemma2-9b-it",
            "deepseek-r1-distill-llama-70b",
        ]
    elif api_key.startswith("sk-or-") or "openrouter.ai" in env_base_url:
        provider = "OpenRouter"
        base_url = env_base_url if env_base_url else "https://openrouter.ai/api/v1"
        primary_model = env_model if env_model and "llama-3.3-70b-instruct:free" not in env_model else "openrouter/free"
        fallbacks = [
            primary_model,
            "openrouter/free",
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "google/gemma-4-31b-it:free",
            "google/gemma-4-26b-a4b-it:free",
        ]
    else:
        # OpenAI or other OpenAI-compatible provider
        provider = "OpenAI-Compatible"
        base_url = env_base_url if env_base_url else "https://api.openai.com/v1"
        primary_model = env_model if env_model else "gpt-4o-mini"
        fallbacks = [primary_model]

    # De-duplicate fallback list while preserving priority order
    seen = set()
    deduped_fallbacks = []
    for m in fallbacks:
        if m and m not in seen:
            seen.add(m)
            deduped_fallbacks.append(m)

    return provider, base_url, deduped_fallbacks, api_key


def _discover_authorized_models(client, provider, api_key, default_models, configured_model=None):
    """
    Queries client.models.list() to get the exact, active model IDs permitted for this key.
    """
    cache_key = f"{provider}:{api_key[:12]}"
    if cache_key in _LIVE_MODELS_CACHE:
        return _LIVE_MODELS_CACHE[cache_key]

    try:
        response = client.models.list()
        raw_ids = [m.id for m in response.data] if hasattr(response, "data") else []
        # Filter for conversational text/reasoning models (skip audio, embeddings, moderation)
        chat_models = [
            mid for mid in raw_ids
            if not any(skip in mid.lower() for skip in ["whisper", "embed", "moderation", "guard", "tts", "dall-e", "audio", "vision", "orpheus", "allam"])
        ]
        if chat_models:
            print(f"[LLM Client] [{provider}] Detected {len(chat_models)} active models on your account: {chat_models[:5]}")
            ordered = []
            if configured_model and configured_model in chat_models:
                ordered.append(configured_model)
            for m in default_models:
                if m in chat_models and m not in ordered:
                    ordered.append(m)
            for m in chat_models:
                if m not in ordered:
                    ordered.append(m)
            _LIVE_MODELS_CACHE[cache_key] = ordered
            return ordered
    except Exception as e:
        print(f"[LLM Client] [{provider}] Model auto-discovery note: {e}")

    return default_models


def get_llm_client():
    provider, base_url, _, api_key = _detect_provider_config()
    return OpenAI(base_url=base_url, api_key=api_key, timeout=60, max_retries=1)


class LLMRateLimitError(RuntimeError):
    """Every key and model is over its usage limit right now."""


def _wait_seconds(message: str) -> float:
    """Groq says 'Please try again in 1m2.5s' / '8.1s' / '350ms'."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m(?!s))?(?:([\d.]+)(ms|s))?", message)
    if not m or not any(m.groups()):
        return 60.0
    secs = float(m.group(3) or 0) / (1000 if m.group(4) == "ms" else 1)
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + secs


def call_llm(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    expect_json: bool = False,
    max_retries: int = 2,
) -> str:
    """
    One LLM call. If everything is briefly rate limited, wait as long as the provider
    asks (up to 25 seconds, twice) instead of failing.
    """
    for final in (False, False, True):
        try:
            return _call_llm_once(system_prompt, user_prompt, temperature, expect_json, max_retries)
        except LLMRateLimitError as e:
            wait = e.args[1]
            if final or wait > 25:
                raise
            print(f"[LLM Client] All models are rate limited; waiting {wait:.0f}s...")
            time.sleep(wait + 0.5)


def _call_llm_once(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    expect_json: bool = False,
    max_retries: int = 2,
) -> str:
    """
    Makes an LLM call with multi-key failover and automatic model fallback.
    If API key #1 fails (rate limit, quota, 401), automatically fails over to key #2, etc.
    """
    api_keys = _collect_api_keys()
    env_model = os.getenv("OPENROUTER_MODEL", "").strip()

    if expect_json:
        system_prompt += (
            "\n\nIMPORTANT: Respond with ONLY valid JSON. "
            "No markdown code fences, no explanation text before or after — "
            "just the raw JSON object."
        )

    last_error = None
    last_provider = "LLM"
    last_models = []

    # Best model first, tried on every key, then the next model: rate limits are per
    # model, so one exhausted model must not make the whole call fail.
    clients = []
    for key_idx, api_key in enumerate(api_keys, 1):
        provider, base_url, default_models, _ = _detect_provider_config(api_key)
        client = OpenAI(base_url=base_url, api_key=api_key, timeout=60, max_retries=0)  # on a rate limit, switch key at once instead of waiting
        models = _discover_authorized_models(client, provider, api_key, default_models, env_model)
        clients.append((key_idx, provider, client, models[:5]))
        last_provider, last_models = provider, models[:5]

    dead_keys = set()
    limited = set()        # (account, model) pairs: keys of one account share one limit
    key_account = {}
    waits = []
    for rank in range(max(len(c[3]) for c in clients)):
        for key_idx, provider, client, models in clients:
            if key_idx in dead_keys or rank >= len(models):
                continue
            model_name = models[rank]
            if (key_account.get(key_idx), model_name) in limited:
                continue
            tag = f"[LLM Client] [{provider} | Key #{key_idx}/{len(api_keys)}] Model '{model_name}'"
            for attempt in range(max_retries + 1):
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        temperature=temperature,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    )
                    content = (response.choices[0].message.content or "").strip()
                    if not content:
                        raise ValueError("empty response")
                    if expect_json:
                        content = content.replace("```json", "").replace("```", "").strip()
                        json.loads(content)
                    print(f"{tag} succeeded.")
                    return content
                except json.JSONDecodeError as e:
                    last_error = e
                    print(f"{tag} returned invalid JSON (attempt {attempt + 1}): {e}")
                except Exception as e:
                    last_error = e
                    print(f"{tag} error: {str(e)[:200]}")
                    if "429" in str(e):
                        account = re.search(r"org_\w+", str(e))
                        key_account[key_idx] = account.group() if account else f"key{key_idx}"
                        limited.add((key_account[key_idx], model_name))
                        waits.append(_wait_seconds(str(e)))
                    if "401" in str(e) or "invalid_api_key" in str(e).lower():
                        dead_keys.add(key_idx)
                    break

    if waits:      # at least one model works, it is only busy: worth waiting for
        raise LLMRateLimitError("The AI service has reached its usage limit.", min(waits))
    raise RuntimeError(
        f"LLM call failed across {len(api_keys)} API key(s) and models ({last_models}) via {last_provider}. "
        f"Last error: {last_error}"
    )


if __name__ == "__main__":
    provider, base_url, default_models, api_key = _detect_provider_config()
    env_model = os.getenv("OPENROUTER_MODEL", "").strip()
    client = OpenAI(base_url=base_url, api_key=api_key)
    models = _discover_authorized_models(client, provider, api_key, default_models, env_model)
    print(f"Detected Provider: {provider}")
    print(f"Base URL: {base_url}")
    print(f"Models Priority: {models}")
    print("\nTesting LLM call...")
    try:
        res = call_llm(
            system_prompt="You are a helpful assistant.",
            user_prompt="Say 'AutoAnalyst LLM is online and operational.' in one sentence.",
            temperature=0.2,
        )
        print("\nModel response:\n", res)
        print("\nConnection test passed!")
    except Exception as err:
        print("\nTest failed with error:", err)
