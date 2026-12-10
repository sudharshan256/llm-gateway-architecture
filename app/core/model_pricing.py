
"""
Estimated provider pricing.

Prices are USD per 1 million tokens.
Unknown or unverified model pricing is intentionally omitted.
"""

MODEL_PRICING = {
    "gemini/gemini-2.5-flash": {
        "provider": "gemini",
        "input_cost_per_1m_tokens": 0.30,
        "output_cost_per_1m_tokens": 2.50,
        "pricing_status": "estimated",
    },
    "groq/openai/gpt-oss-120b": {
        "provider": "groq",
        "input_cost_per_1m_tokens": 0.33,
        "output_cost_per_1m_tokens": 0.71,
        "pricing_status": "estimated",
    },
}


def get_model_pricing(model: str) -> dict | None:
    return MODEL_PRICING.get(model)
