"""Centralized Gemini model configuration and structured output."""

import os
import time

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Paces ALL model calls (one shared limiter). Gemini's free tier allows 15 requests per
# minute, so the default of 0.2 per second (12 per minute) stays safely under it.
_LIMITER = InMemoryRateLimiter(
    requests_per_second=float(os.getenv("LLM_REQUESTS_PER_SECOND", "0.2")),
    check_every_n_seconds=0.1,
    max_bucket_size=1,
)


def model_name(model: str | None = None) -> str:
    return model or os.getenv("LLM_MODEL", DEFAULT_MODEL)


def get_llm(model: str | None = None):
    """Create the configured Gemini chat model."""
    name = model_name(model)

    if not name.startswith("gemini-"):
        raise ValueError(
            f"Unsupported model '{name}'. This configuration currently uses Gemini."
        )

    # Gemini 3.x ignores temperature (and warns), so it is not passed.
    return ChatGoogleGenerativeAI(
        model=name, timeout=60, max_retries=2, rate_limiter=_LIMITER
    )


def structured_llm(schema, model: str | None = None):
    """Return a model configured for Pydantic structured output."""
    return get_llm(model).with_structured_output(schema)


def structured_invoke(schema, messages, attempts: int = 2):
    """Try the main model, then an optional fallback model, with a short backoff."""
    candidates = [None] * attempts

    fallback = os.getenv("FALLBACK_LLM_MODEL")
    if fallback:
        candidates.append(fallback)

    last_error = None

    for i, model in enumerate(candidates):
        if i > 0:
            time.sleep(2 * i)  # free tier returns 429 when called too fast
        try:
            result = structured_llm(schema, model).invoke(messages)

            if result is None:
                raise ValueError("Model returned no structured output.")

            return result

        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Structured output failed after {len(candidates)} attempts: {last_error}"
    )