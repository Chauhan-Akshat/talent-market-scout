
"""One place that creates models, so switching provider is just an env-var change."""

import os

from langchain.chat_models import init_chat_model

DEFAULT_MODEL = "google_genai:gemini-2.5-flash"


def model_name(model: str | None = None) -> str:
    return model or os.getenv("LLM_MODEL", DEFAULT_MODEL)


def get_llm(model: str | None = None):
    # temperature 0 = as repeatable as possible
    return init_chat_model(model_name(model), temperature=0)


def structured_llm(schema, model: str | None = None):
    """A model that must answer in the shape of a Pydantic class."""
    llm = get_llm(model)

    if model_name(model).startswith("openai:"):
        return llm.with_structured_output(schema, method="function_calling")

    return llm.with_structured_output(schema)


def structured_invoke(schema, messages, attempts: int = 2):
    """Call the model for structured output with retries and an optional fallback model."""

    candidates: list[str | None] = [None] * attempts
    fallback = os.getenv("FALLBACK_LLM_MODEL")

    if fallback:
        candidates.append(fallback)

    last_error = None

    for model in candidates:
        try:
            result = structured_llm(schema, model).invoke(messages)

            if result is None:
                raise ValueError("model returned no structured output")

            return result

        except Exception as e:
            last_error = e

    raise RuntimeError(
        f"Structured output failed after {len(candidates)} attempts: {last_error}"
    )
