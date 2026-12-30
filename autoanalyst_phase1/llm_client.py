"""
llm_client.py — Universal LLM Client supporting Groq, OpenRouter, and OpenAI.
Automatically detects provider by API key prefix or explicit configuration.
Dynamically discovers live, authorized models on the provider so decommissioned
or unavailable models are automatically avoided.
"""

import os
import json
from dotenv import load_dotenv
from openai import OpenAI

# Locate .env right next to this file
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(dotenv_path=ENV_PATH, override=True)

# Cache for dynamic model discovery
_LIVE_MODELS_CACHE = {}


def _collect_api_keys() -> list[str]:
    """
    Collects one or more API keys from .env in priority order.
    Supports comma-separated keys in OPENROUTER_API_KEY / GROQ_API_KEYS
    as well as numbered backup keys (GROQ_API_KEY_2, GROQ_API_KEY_3, OPENROUTER_API_KEY_2, etc.).
    """
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    raw_vars = [
        os.getenv("OPENROUTER_API_KEY", ""),
        os.getenv("GROQ_API_KEYS", ""),
        os.getenv("GROQ_API_KEY", ""),
        os.getenv("GROQ_API_KEY_2", ""),
        os.getenv("GROQ_API_KEY_3", ""),
        os.getenv("OPENROUTER_API_KEY_2", ""),
        os.getenv("OPENROUTER_API_KEY_3", ""),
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

    # Detect provider based on key prefix or explicit base_url
    if api_key.startswith("gsk_") or "groq.com" in env_base_url:
        provider = "Groq"
        base_url = env_base_url if env_base_url else "https://api.groq.com/openai/v1"
        primary_model = env_model if env_model else "llama-3.3-70b-versatile"
        fallbacks = [
            primary_model,
            "llama-3.3-70b-versatile",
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
            if not any(skip in mid.lower() for skip in ["whisper", "embed", "moderation", "guard", "tts", "dall-e", "audio", "vision"])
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
    return OpenAI(base_url=base_url, api_key=api_key)


def call_llm(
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

    for key_idx, api_key in enumerate(api_keys, 1):
        provider, base_url, default_models, _ = _detect_provider_config(api_key)
        client = OpenAI(base_url=base_url, api_key=api_key)
        models_to_try = _discover_authorized_models(client, provider, api_key, default_models, env_model)
        last_provider = provider
        last_models = models_to_try

        for model_name in models_to_try:
            print(f"[LLM Client] [{provider} | Key #{key_idx}/{len(api_keys)}] Requesting model '{model_name}'...")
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
                    content = response.choices[0].message.content.strip()

                    if expect_json:
                        cleaned = content.replace("```json", "").replace("```", "").strip()
                        json.loads(cleaned)
                        print(f"[LLM Client] [{provider} | Key #{key_idx}] Model '{model_name}' succeeded (JSON validated).")
                        return cleaned

                    print(f"[LLM Client] [{provider} | Key #{key_idx}] Model '{model_name}' succeeded.")
                    return content

                except json.JSONDecodeError as e:
                    last_error = e
                    print(f"[LLM Client] [{provider} | Key #{key_idx}] JSON format warning (attempt {attempt + 1}): {e}. Retrying...")
                    continue
                except Exception as e:
                    last_error = e
                    print(f"[LLM Client] [{provider} | Key #{key_idx}] Model '{model_name}' error: {e}")
                    # If auth/rate-limit error on this key, move straight to next key instead of retrying all models
                    err_s = str(e).lower()
                    if "401" in err_s or "invalid_api_key" in err_s or "rate_limit" in err_s or "429" in err_s:
                        break
                    break  # try next fallback model

            err_s = str(last_error or "").lower()
            if "401" in err_s or "invalid_api_key" in err_s or "429" in err_s or "rate_limit" in err_s:
                break  # fail over immediately to next API key

        if key_idx < len(api_keys):
            print(f"[LLM Client] Key #{key_idx} failed — failing over to backup Key #{key_idx + 1}...")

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
