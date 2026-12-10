
import pytest
from unittest.mock import AsyncMock

from app.services import llm


class ProviderError(Exception):
    def __init__(self, status_code):
        super().__init__(f"Provider returned {status_code}")
        self.status_code = status_code


@pytest.fixture
def provider_keys(monkeypatch):
    monkeypatch.setattr(llm.settings, "GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setattr(llm.settings, "GROQ_API_KEY", "test-groq-key")


@pytest.mark.asyncio
async def test_temporary_error_triggers_groq_fallback(
    monkeypatch,
    provider_keys,
):
    mock_response = object()
    mock_acompletion = AsyncMock(
        side_effect=[ProviderError(503), mock_response]
    )

    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{"role": "user", "content": "Hello"}]
    )

    assert response is mock_response
    assert provider == "groq"
    assert model == llm.FALLBACK_MODEL
    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] == "ProviderError (HTTP 503)"
    assert mock_acompletion.await_count == 2


@pytest.mark.asyncio
async def test_permanent_error_does_not_trigger_fallback(
    monkeypatch,
    provider_keys,
):
    mock_acompletion = AsyncMock(side_effect=ProviderError(401))
    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    with pytest.raises(ProviderError):
        await llm.generate_response(
            messages=[{"role": "user", "content": "Hello"}]
        )

    assert mock_acompletion.await_count == 1


@pytest.mark.asyncio
async def test_gemini_success_skips_groq(
    monkeypatch,
    provider_keys,
):
    mock_response = object()
    mock_acompletion = AsyncMock(return_value=mock_response)
    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{"role": "user", "content": "Hello"}]
    )

    assert response is mock_response
    assert provider == "gemini"
    assert model == llm.DEFAULT_MODEL
    assert metadata["fallback_used"] is False
    assert metadata["fallback_reason"] is None
    assert mock_acompletion.await_count == 1


@pytest.mark.asyncio
async def test_both_provider_failures_are_reported(
    monkeypatch,
    provider_keys,
):
    mock_acompletion = AsyncMock(
        side_effect=[ProviderError(503), ProviderError(502)]
    )
    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    with pytest.raises(RuntimeError, match="Both LLM providers failed"):
        await llm.generate_response(
            messages=[{"role": "user", "content": "Hello"}]
        )

    assert mock_acompletion.await_count == 2


@pytest.mark.asyncio
async def test_timeout_error_triggers_fallback(
    monkeypatch,
    provider_keys,
):
    mock_response = object()
    mock_acompletion = AsyncMock(
        side_effect=[TimeoutError("Provider timed out"), mock_response]
    )
    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    response, provider, model, metadata = await llm.generate_response(
        messages=[{"role": "user", "content": "Hello"}]
    )

    assert response is mock_response
    assert provider == "groq"
    assert metadata["fallback_used"] is True
    assert metadata["fallback_reason"] == "TimeoutError"
    assert mock_acompletion.await_count == 2


@pytest.mark.asyncio
async def test_provider_timeout_is_passed_to_litellm(
    monkeypatch,
    provider_keys,
):
    mock_response = object()
    mock_acompletion = AsyncMock(return_value=mock_response)
    monkeypatch.setattr(llm, "acompletion", mock_acompletion)

    await llm.call_provider(
        provider="gemini",
        messages=[{"role": "user", "content": "Hello"}],
        temperature=0.7,
        max_tokens=100,
    )

    assert (
        mock_acompletion.await_args.kwargs["timeout"]
        == llm.settings.PROVIDER_TIMEOUT_SECONDS
    )


def test_transient_status_codes_are_recognized():
    for status_code in llm.TRANSIENT_STATUS_CODES:
        error = ProviderError(status_code)
        assert llm.should_fallback(error) is True


def test_authentication_error_is_not_retryable():
    assert llm.should_fallback(ProviderError(401)) is False
    assert llm.should_fallback(ProviderError(403)) is False
