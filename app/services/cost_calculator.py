
from app.core.model_pricing import get_model_pricing


def calculate_llm_cost(
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> float | None:
    """
    Calculate estimated USD cost.

    Returns None when pricing or token usage is unavailable.
    Never treats unknown pricing as free.
    """

    pricing = get_model_pricing(model)

    if pricing is None:
        return None

    if prompt_tokens is None or completion_tokens is None:
        return None

    if (
        not isinstance(prompt_tokens, int)
        or isinstance(prompt_tokens, bool)
        or not isinstance(completion_tokens, int)
        or isinstance(completion_tokens, bool)
    ):
        return None

    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("Token counts cannot be negative.")

    input_cost = (
        prompt_tokens
        * pricing["input_cost_per_1m_tokens"]
        / 1_000_000
    )

    output_cost = (
        completion_tokens
        * pricing["output_cost_per_1m_tokens"]
        / 1_000_000
    )

    return round(input_cost + output_cost, 10)
