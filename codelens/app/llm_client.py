"""
LLM client with configurable provider (Phase 5: multi-LLM).

Design decisions:
- Single function `ask_llm()` hides the provider-specific API behind a
  uniform interface. Downstream code never imports openai/anthropic/gemini
  directly — it always goes through this module.
- Lazy imports: provider libraries (anthropic, google-generativeai) are
  imported inside their respective _ask_* functions, not at module level.
  This means if a user only has openai installed, the app starts fine and
  only fails when they actually try to use anthropic/gemini. Clean UX.
- temperature=0 everywhere by default. We want deterministic, grounded answers.
  Some providers cap temperature at 1.0 (Gemini), we clamp accordingly.
- The system prompt is passed in by the caller (not hardcoded here).
  This module is just the transport layer — Strategy pattern.
- Anthropic uses a separate `system` parameter (not a message role).
- Gemini uses google.generativeai with GenerationConfig for temperature/tokens.
  System instruction is passed as `system_instruction` to GenerativeModel.
- Phase 9: `stream_llm()` mirrors `ask_llm()` but yields string chunks
  (tokens/deltas) instead of returning a single string. Each provider's
  streaming API is wrapped in a private _stream_* generator so callers
  always interact with the same Iterator[str] interface.

Interview note: This is the "Strategy pattern" — swapping implementations
without changing the calling code. The env var (LLM_PROVIDER) picks the strategy.

Supported providers:
  openai    → gpt-4o-mini (default), gpt-4o, gpt-3.5-turbo, etc.
  anthropic → claude-3-5-haiku-20241022 (default), claude-3-5-sonnet-20241022, etc.
  gemini    → gemini-1.5-flash (default), gemini-1.5-pro, etc.
"""

import logging
from typing import Iterator

logger = logging.getLogger(__name__)

# Default models per provider — used in .env.example and CLI help text
PROVIDER_DEFAULTS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-20241022",
    "gemini": "gemini-3.5-flash-lite",
}

SUPPORTED_PROVIDERS = tuple(PROVIDER_DEFAULTS.keys())


def ask_llm(
    prompt: str,
    system_prompt: str = "",
    provider: str = "openai",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> str:
    """Send a prompt to the configured LLM and return the response text.

    Args:
        prompt: The user/main prompt.
        system_prompt: Optional system-level instructions for the LLM.
        provider: LLM provider ("openai", "anthropic", "gemini").
        model: Model name. If empty, uses the provider's default from PROVIDER_DEFAULTS.
        api_key: API key for the provider.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens: Maximum tokens in the response.

    Returns:
        The LLM's response text.

    Raises:
        ValueError: If the provider is not supported.
        ImportError: If the provider's library is not installed.
    """
    resolved_model = model or PROVIDER_DEFAULTS.get(provider, "")

    logger.info("ask_llm: provider=%s model=%s", provider, resolved_model)

    if provider == "openai":
        return _ask_openai(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    elif provider == "anthropic":
        return _ask_anthropic(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    elif provider == "gemini":
        return _ask_gemini(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}. "
            f"Set LLM_PROVIDER in your .env file."
        )


def stream_llm(
    prompt: str,
    system_prompt: str = "",
    provider: str = "openai",
    model: str = "",
    api_key: str = "",
    temperature: float = 0.0,
    max_tokens: int = 2048,
) -> Iterator[str]:
    """Stream tokens from the LLM one chunk at a time (Phase 9).

    Same interface as ask_llm() but yields string chunks (tokens/deltas)
    instead of returning a single string. Callers iterate:

        for token in stream_llm(prompt, ...):
            print(token, end="", flush=True)

    Each yielded string is a raw text delta — may be a single word,
    a few characters, or occasionally an empty string (skip those).

    Args:
        prompt: The user/main prompt.
        system_prompt: Optional system-level instructions.
        provider: LLM provider ("openai", "anthropic", "gemini").
        model: Model name. Empty = provider default.
        api_key: API key for the provider.
        temperature: Sampling temperature (0 = deterministic).
        max_tokens: Maximum tokens in the response.

    Yields:
        str: Text chunks as they arrive from the provider.

    Raises:
        ValueError: If the provider is not supported.
        ImportError: If the provider's library is not installed.
    """
    resolved_model = model or PROVIDER_DEFAULTS.get(provider, "")
    logger.info("stream_llm: provider=%s model=%s", provider, resolved_model)

    if provider == "openai":
        yield from _stream_openai(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    elif provider == "anthropic":
        yield from _stream_anthropic(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    elif provider == "gemini":
        yield from _stream_gemini(prompt, system_prompt, resolved_model, api_key, temperature, max_tokens)
    else:
        raise ValueError(
            f"Unsupported LLM provider: '{provider}'. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}. "
            f"Set LLM_PROVIDER in your .env file."
        )


# ── OpenAI ───────────────────────────────────────────────────────────────────

def _ask_openai(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Call OpenAI's chat completion API."""
    from openai import OpenAI  # lazy import (already a hard dep, but consistent style)

    client = OpenAI(api_key=api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        err_str = str(exc)
        if "insufficient_quota" in err_str or "credit_balance_exhausted" in err_str or "429" in err_str:
            raise RuntimeError(
                "\n[OpenAI RateLimitError: 429 Insufficient Quota]\n"
                "Your OpenAI account has 0 credits remaining.\n\n"
                "To fix this, you have two options:\n"
                "1. (100% Free) Use Google Gemini instead! Get a free key at https://aistudio.google.com/ and set in .env:\n"
                "   LLM_PROVIDER=gemini\n"
                "   LLM_MODEL=gemini-1.5-flash\n"
                "   GEMINI_API_KEY=AIzaSy...\n\n"
                "2. Add prepaid credits to your OpenAI account at:\n"
                "   https://platform.openai.com/settings/organization/billing/\n"
            ) from exc
        raise

    text = response.choices[0].message.content or ""
    logger.debug("OpenAI response (%d chars): %s...", len(text), text[:100])
    return text



def _stream_openai(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    """Stream tokens from OpenAI's chat completion API.

    Uses stream=True which returns a generator of ChatCompletionChunk objects.
    Each chunk's delta.content holds the incremental text (may be None for
    role/finish chunks — we skip those).
    """
    from openai import OpenAI

    client = OpenAI(api_key=api_key)

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        with client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        ) as stream:
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:  # Skip None / empty deltas
                    yield delta
    except Exception as exc:
        err_str = str(exc)
        if "insufficient_quota" in err_str or "credit_balance_exhausted" in err_str or "429" in err_str:
            raise RuntimeError(
                "\n[OpenAI RateLimitError: 429 Insufficient Quota]\n"
                "Your OpenAI account has 0 credits remaining.\n\n"
                "To fix this, you have two options:\n"
                "1. (100% Free) Use Google Gemini instead! Get a free key at https://aistudio.google.com/ and set in .env:\n"
                "   LLM_PROVIDER=gemini\n"
                "   LLM_MODEL=gemini-1.5-flash\n"
                "   GEMINI_API_KEY=AIzaSy...\n\n"
                "2. Add prepaid credits to your OpenAI account at:\n"
                "   https://platform.openai.com/settings/organization/billing/\n"
            ) from exc
        raise



# ── Anthropic ────────────────────────────────────────────────────────────────

def _ask_anthropic(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Call Anthropic's Messages API (Claude).

    Anthropic's API differs from OpenAI in two key ways:
    1. The system prompt is a top-level parameter, not a message role.
    2. max_tokens is required (not optional).
    """
    try:
        import anthropic
    except ImportError as e:
        raise ImportError(
            "The 'anthropic' package is required to use the Anthropic provider. "
            "Install it with: pip install anthropic"
        ) from e

    client = anthropic.Anthropic(api_key=api_key)

    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    response = client.messages.create(**kwargs)

    # Anthropic returns a list of content blocks; we join all text blocks.
    text = "".join(
        block.text for block in response.content if hasattr(block, "text")
    )
    logger.debug("Anthropic response (%d chars): %s...", len(text), text[:100])
    return text


def _stream_anthropic(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    """Stream tokens from Anthropic's Messages API.

    Uses client.messages.stream() context manager which yields
    text_delta events. We yield each delta's text directly.
    """
    try:
        import anthropic
    except ImportError as e:
        raise ImportError(
            "The 'anthropic' package is required to use the Anthropic provider. "
            "Install it with: pip install anthropic"
        ) from e

    client = anthropic.Anthropic(api_key=api_key)

    kwargs: dict = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system_prompt:
        kwargs["system"] = system_prompt

    with client.messages.stream(**kwargs) as stream:
        for text_chunk in stream.text_stream:
            if text_chunk:
                yield text_chunk


# ── Gemini ───────────────────────────────────────────────────────────────────

def _ask_gemini(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Call Google's Gemini API.

    Gemini differs from OpenAI:
    1. System instruction is set at model-init time, not per-message.
    2. Uses GenerationConfig for temperature and max_output_tokens.
    3. Temperature must be in [0.0, 2.0]; we clamp to be safe.
    4. The SDK uses generate_content() not chat.completions.create().
    """
    try:
        import google.generativeai as genai
    except ImportError as e:
        raise ImportError(
            "The 'google-generativeai' package is required to use the Gemini provider. "
            "Install it with: pip install google-generativeai"
        ) from e

    genai.configure(api_key=api_key)

    generation_config = genai.GenerationConfig(
        temperature=min(max(temperature, 0.0), 2.0),  # Gemini clamps at 2.0
        max_output_tokens=max_tokens,
    )

    model_kwargs: dict = {"model_name": model, "generation_config": generation_config}
    if system_prompt:
        model_kwargs["system_instruction"] = system_prompt

    gemini_model = genai.GenerativeModel(**model_kwargs)
    response = gemini_model.generate_content(prompt)

    text = response.text or ""
    logger.debug("Gemini response (%d chars): %s...", len(text), text[:100])
    return text


def _stream_gemini(
    prompt: str,
    system_prompt: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
) -> Iterator[str]:
    """Stream tokens from the Gemini API.

    Uses generate_content(stream=True) which returns an iterable of
    GenerateContentResponse chunks. Each chunk's .text holds the delta.
    """
    try:
        import google.generativeai as genai
    except ImportError as e:
        raise ImportError(
            "The 'google-generativeai' package is required to use the Gemini provider. "
            "Install it with: pip install google-generativeai"
        ) from e

    genai.configure(api_key=api_key)

    generation_config = genai.GenerationConfig(
        temperature=min(max(temperature, 0.0), 2.0),
        max_output_tokens=max_tokens,
    )

    model_kwargs: dict = {"model_name": model, "generation_config": generation_config}
    if system_prompt:
        model_kwargs["system_instruction"] = system_prompt

    gemini_model = genai.GenerativeModel(**model_kwargs)

    for chunk in gemini_model.generate_content(prompt, stream=True):
        text = chunk.text
        if text:
            yield text
