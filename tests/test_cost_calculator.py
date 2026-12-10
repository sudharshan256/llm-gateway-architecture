
import pytest

from app.services.cost_calculator import calculate_llm_cost


def test_gemini_cost_calculation():
    cost = calculate_llm_cost(
        model="gemini/gemini-2.5-flash",
        prompt_tokens=10000,
        completion_tokens=2000
    )

    assert cost == pytest.approx(0.008)


def test_groq_cost_calculation():
    cost = calculate_llm_cost(
        model="groq/openai/gpt-oss-120b",
        prompt_tokens=10000,
        completion_tokens=2000
    )

    expected_cost = (
        (10000 * 0.33 / 1_000_000)
        + (2000 * 0.71 / 1_000_000)
    )

    assert cost == pytest.approx(expected_cost)


def test_unknown_model_returns_none():
    cost = calculate_llm_cost(
        model="unknown/model",
        prompt_tokens=1000,
        completion_tokens=500
    )

    assert cost is None


@pytest.mark.parametrize(
    "prompt_tokens, completion_tokens",
    [
        (-1, 100),
        (100, -1),
        (-1, -1)
    ]
)
def test_negative_token_counts_raise_error(
    prompt_tokens,
    completion_tokens
):
    with pytest.raises(ValueError):
        calculate_llm_cost(
            model="gemini/gemini-2.5-flash",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens
        )
