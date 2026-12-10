
"""
Intelligent model routing.

Selects an LLM based on ML-predicted prompt complexity.
"""

from app.core.model_pricing import get_model_pricing


GEMINI_MODEL = "gemini/gemini-2.5-flash"
GROQ_MODEL = "groq/openai/gpt-oss-120b"
CLOUDFLARE_MODEL = (
    "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast"
)


def select_model(
    prediction: dict,
    requested_model: str = "auto"
) -> str:
    """
    Select a model using either:
    1. Explicit client selection.
    2. ML-based automatic routing.
    """

    available_models = {
        GEMINI_MODEL,
        GROQ_MODEL,
        CLOUDFLARE_MODEL
    }

    # Explicit model selection takes priority.
    if requested_model != "auto":
        if requested_model not in available_models:
            raise ValueError("Unsupported model.")

        return requested_model

    complexity = prediction.get("complexity", "unknown")

    confidence_status = prediction.get(
        "complexity_status",
        "low"
    )

    # Use the balanced default for uncertain predictions.
    if confidence_status != "high":
        return GEMINI_MODEL

    routing_table = {
        "simple": GEMINI_MODEL,
        "moderate": CLOUDFLARE_MODEL,
        "complex": GROQ_MODEL,
        "advanced": GROQ_MODEL,
    }

    return routing_table.get(complexity, GEMINI_MODEL)

def get_provider_for_model(model: str) -> str | None:
    """Identify the provider from a model identifier."""

    providers = {
        GEMINI_MODEL: "gemini",
        GROQ_MODEL: "groq",
        CLOUDFLARE_MODEL: "cloudflare",
    }

    return providers.get(model)
