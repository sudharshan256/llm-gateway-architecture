
import pytest
from unittest.mock import AsyncMock, call
from types import SimpleNamespace

from app.services import llm
from app.services.model_router import (
    GEMINI_MODEL,
    GROQ_MODEL,
    CLOUDFLARE_MODEL,
)
from app.core.config import settings


class ProviderError(Exception):
    status_code = 503


def make_prediction(complexity="complex"):
    return {
        "task_category": "general_knowledge",
        "category_confidence": 0.95,
        "category_status": "high",
        "complexity": complexity,
        "complexity_confidence": 0.95,
        "complexity_status": "high",
    }


@pytest.fixture
def configure_providers(monkeypatch):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-groq-key")
    monkeypatch.setattr(
        settings,
        "CLOUDFLARE_API_TOKEN",
        "test-cloudflare-token",
    )
    monkeypatch.setattr(
        settings,
        "CLOUDFLARE_ACCOUNT_ID",
        "test-account-id",
    )


@pytest.mark.parametrize(
    "model, expected_order",
    [
        (GEMINI_MODEL, ["gemini", "groq", "cloudflare"]),
        (GROQ_MODEL, ["groq", "gemini", "cloudflare"]),
        (CLOUDFLARE_MODEL, ["cloudflare", "gemini", "groq"]),
    ],
)
def test_provider_order(model, expected_order):
    assert llm.get_provider_order(model) == expected_order


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model, expected_first, expected_second",
    [
        ("auto", "groq", "gemini"),
        (GEMINI_MODEL, "gemini", "groq"),
        (GROQ_MODEL, "groq", "gemini"),
        (CLOUDFLARE_MODEL, "cloudflare", "gemini"),
    ],
)
async def test_transient_failure_triggers_failover(
    requested_model,
    expected_first,
    expected_second,
    configure_providers,
    monkeypatch,
):
    messages = [{"role": "user", "content": "Explain Python."}]
    fake_response = SimpleNamespace(id="mock-response")

    mock_call = AsyncMock(
        side_effect=[
            ProviderError("Temporary provider failure"),
            fake_response,
        ]
    )
    monkeypatch.setattr(llm, "call_provider", mock_call)

    response, provider, model, metadata = await llm.generate_response(
        messages=messages,
        prediction=make_prediction(),
        requested_model=requested_model,
    )

    assert response is fake_response
    assert provider == expected_second

    assert mock_call.await_args_list == [
        call(
            provider=expected_first,
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        ),
        call(
            provider=expected_second,
            messages=messages,
            temperature=0.7,
            max_tokens=500,
        ),
    ]

    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] is not None


@pytest.mark.asyncio
async def test_permanent_error_does_not_trigger_failover(
    configure_providers,
    monkeypatch,
):
    mock_call = AsyncMock(
        side_effect=ValueError("Invalid provider request")
    )
    monkeypatch.setattr(llm, "call_provider", mock_call)

    with pytest.raises(ValueError):
        await llm.generate_response(
            messages=[{"role": "user", "content": "Explain Python."}],
            prediction=make_prediction(),
        )

    assert mock_call.await_count == 1


@pytest.mark.asyncio
async def test_all_provider_failures(
    configure_providers,
    monkeypatch,
):
    mock_call = AsyncMock(
        side_effect=ProviderError("Temporary failure")
    )
    monkeypatch.setattr(llm, "call_provider", mock_call)

    with pytest.raises(
        RuntimeError,
        match="All available LLM providers failed",
    ):
        await llm.generate_response(
            messages=[{"role": "user", "content": "Explain Python."}],
            prediction=make_prediction(),
        )

    assert mock_call.await_count == 3


@pytest.mark.asyncio
async def test_missing_preferred_provider_credentials_triggers_fallback(
    configure_providers,
    monkeypatch,
):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    fake_response = SimpleNamespace(id="mock-fallback-response")

    mock_call = AsyncMock(return_value=fake_response)
    monkeypatch.setattr(llm, "call_provider", mock_call)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{
            "role": "user",
            "content": "What is the capital of Japan.",
        }],
        prediction=make_prediction("simple"),
        requested_model="auto",
    )

    assert response is fake_response
    assert provider == "groq"
    assert mock_call.await_count == 1
    assert mock_call.await_args.kwargs["provider"] == "groq"
    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] == "gemini_credentials_missing"


@pytest.mark.asyncio
async def test_first_fallback_reason_is_preserved(
    configure_providers,
    monkeypatch,
):
    fake_response = SimpleNamespace(id="cloudflare-response")

    mock_call = AsyncMock(
        side_effect=[
            ProviderError("Groq temporary failure"),
            ProviderError("Gemini temporary failure"),
            fake_response,
        ]
    )
    monkeypatch.setattr(llm, "call_provider", mock_call)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{"role": "user", "content": "Solve a complex task."}],
        prediction=make_prediction("complex"),
        requested_model="auto",
    )

    assert response is fake_response
    assert provider == "cloudflare"
    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] == "groq: ProviderError (HTTP 503)"
    assert mock_call.await_count == 3


@pytest.mark.asyncio
async def test_explicit_model_still_allows_provider_failover(
    configure_providers,
    monkeypatch,
):
    fake_response = SimpleNamespace(id="fallback-response")

    mock_call = AsyncMock(
        side_effect=[
            ProviderError("Groq temporarily unavailable"),
            fake_response,
        ]
    )
    monkeypatch.setattr(llm, "call_provider", mock_call)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{"role": "user", "content": "Hello"}],
        prediction=make_prediction("complex"),
        requested_model=GROQ_MODEL,
    )

    assert response is fake_response
    assert provider == "gemini"
    assert metadata["fallback_used"] is True
    assert mock_call.await_count == 2
