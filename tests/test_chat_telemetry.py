
import pytest
from unittest.mock import AsyncMock
from types import SimpleNamespace

from httpx import ASGITransport, AsyncClient

from app.main import app
from app.core.config import settings
from app.core.redis import redis_client
from app.core.database import SessionLocal
from app.models.telemetry import RequestTelemetry

from app.services.cache import generate_cache_key
from app.services.llm import DEFAULT_MODEL, FALLBACK_MODEL
from app.services.model_router import select_model

import app.routes.chat as chat_route


def get_headers():
    if not settings.GATEWAY_API_KEY:
        pytest.skip("Gateway API key is not configured.")
    return {"X-API-Key": settings.GATEWAY_API_KEY}


def get_payload(prompt):
    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.7,
        "max_tokens": 500,
    }


def get_prediction():
    return {
        "task_category": "coding",
        "category_confidence": 0.95,
        "category_status": "high",
        "complexity": "simple",
        "complexity_confidence": 0.90,
        "complexity_status": "high",
    }


def get_cache_key(prompt):
    messages = [{"role": "user", "content": prompt}]
    selected_model = select_model(get_prediction())

    return generate_cache_key({
        "model": selected_model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 500,
        "cache_version": "v7",
        "routing_version": "v5",
    })


def get_fake_response():
    response_data = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 123456789,
        "model": DEFAULT_MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "This is a test response.",
            },
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 30,
            "total_tokens": 50,
        },
    }
    return SimpleNamespace(model_dump=lambda: response_data)


async def allow_request(client_id):
    return True, 9, 0


def read_telemetry(request_id):
    db = SessionLocal()
    try:
        record = (
            db.query(RequestTelemetry)
            .filter(RequestTelemetry.request_id == request_id)
            .first()
        )
        if record is None:
            return None

        return {
            "request_id": record.request_id,
            "cache_status": record.cache_status,
            "success": record.success,
            "provider": record.provider,
            "model": record.model,
            "fallback_used": record.fallback_used,
            "fallback_reason": record.fallback_reason,
            "prompt_tokens": record.prompt_tokens,
            "completion_tokens": record.completion_tokens,
            "total_tokens": record.total_tokens,
            "status_code": record.status_code,
            "estimated_cost_usd": record.estimated_cost_usd,
            "latency_ms": record.latency_ms,
        }
    finally:
        db.close()


def delete_telemetry(request_ids):
    if not request_ids:
        return

    db = SessionLocal()
    try:
        (
            db.query(RequestTelemetry)
            .filter(RequestTelemetry.request_id.in_(request_ids))
            .delete(synchronize_session=False)
        )
        db.commit()
    finally:
        db.close()


def install_chat_mocks(monkeypatch, mock_llm):
    monkeypatch.setattr(chat_route, "generate_response", mock_llm)
    monkeypatch.setattr(
        chat_route,
        "analyze_prompt",
        lambda prompt: get_prediction(),
    )
    monkeypatch.setattr(
        chat_route,
        "is_request_allowed",
        allow_request,
    )


@pytest.mark.asyncio
async def test_chat_cache_miss_and_hit(monkeypatch):
    prompt = "Explain Python functions."
    cache_key = get_cache_key(prompt)
    request_ids = []

    mock_llm = AsyncMock(return_value=(
        get_fake_response(),
        "gemini",
        DEFAULT_MODEL,
        {"fallback_used": False, "fallback_reason": None},
    ))
    install_chat_mocks(monkeypatch, mock_llm)

    try:
        await redis_client.delete(cache_key)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            first = await client.post(
                "/v1/chat/completions",
                json=get_payload(prompt),
                headers=get_headers(),
            )

            assert first.status_code == 200
            assert first.headers["X-Cache"] == "MISS"
            first_id = first.headers["X-Request-ID"]
            request_ids.append(first_id)

            second = await client.post(
                "/v1/chat/completions",
                json=get_payload(prompt),
                headers=get_headers(),
            )

            assert second.status_code == 200
            assert second.headers["X-Cache"] == "HIT"
            second_id = second.headers["X-Request-ID"]
            request_ids.append(second_id)

        assert mock_llm.await_count == 1

        miss = read_telemetry(first_id)
        assert miss is not None
        assert miss["cache_status"] == "MISS"
        assert miss["success"] is True
        assert miss["provider"] == "gemini"
        assert miss["total_tokens"] == 50
        assert miss["estimated_cost_usd"] == pytest.approx(0.000081)
        assert miss["status_code"] == 200

        hit = read_telemetry(second_id)
        assert hit is not None
        assert hit["cache_status"] == "HIT"
        assert hit["success"] is True
        assert hit["provider"] == "gemini"
        assert hit["prompt_tokens"] == 0
        assert hit["completion_tokens"] == 0
        assert hit["total_tokens"] == 0
        assert hit["estimated_cost_usd"] == 0.0
        assert hit["status_code"] == 200

    finally:
        await redis_client.delete(cache_key)
        delete_telemetry(request_ids)


@pytest.mark.asyncio
async def test_chat_fallback_telemetry(monkeypatch):
    prompt = "Explain database indexing."
    cache_key = get_cache_key(prompt)
    request_ids = []

    mock_llm = AsyncMock(return_value=(
        get_fake_response(),
        "groq",
        FALLBACK_MODEL,
        {
            "fallback_used": True,
            "fallback_reason": "RateLimitError (HTTP 429)",
        },
    ))
    install_chat_mocks(monkeypatch, mock_llm)

    try:
        await redis_client.delete(cache_key)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=get_payload(prompt),
                headers=get_headers(),
            )

        assert response.status_code == 200

        request_id = response.headers["X-Request-ID"]
        request_ids.append(request_id)

        assert response.headers["X-Provider"] == "groq"
        assert response.headers["X-Fallback-Used"] == "true"

        record = read_telemetry(request_id)
        assert record is not None
        assert record["success"] is True
        assert record["provider"] == "groq"
        assert record["model"] == FALLBACK_MODEL
        assert record["fallback_used"] is True
        assert record["fallback_reason"] == "RateLimitError (HTTP 429)"
        assert record["estimated_cost_usd"] == pytest.approx(0.0000279)
        assert record["cache_status"] == "MISS"
        assert record["status_code"] == 200

    finally:
        await redis_client.delete(cache_key)
        delete_telemetry(request_ids)


@pytest.mark.asyncio
async def test_chat_llm_failure_telemetry(monkeypatch):
    prompt = "Explain machine learning."
    cache_key = get_cache_key(prompt)
    request_ids = []

    mock_llm = AsyncMock(
        side_effect=RuntimeError("Simulated LLM failure")
    )
    install_chat_mocks(monkeypatch, mock_llm)

    try:
        await redis_client.delete(cache_key)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=get_payload(prompt),
                headers=get_headers(),
            )

        assert response.status_code == 502

        request_id = response.headers["X-Request-ID"]
        request_ids.append(request_id)

        record = read_telemetry(request_id)
        assert record is not None
        assert record["success"] is False
        assert record["cache_status"] == "MISS"
        assert record["status_code"] == 502
        assert record["latency_ms"] is not None
        assert record["latency_ms"] >= 0

    finally:
        await redis_client.delete(cache_key)
        delete_telemetry(request_ids)


@pytest.mark.asyncio
async def test_cache_write_failure_returns_successful_bypass(monkeypatch):
    prompt = "Explain cache bypass behaviour."
    cache_key = get_cache_key(prompt)
    request_ids = []

    mock_llm = AsyncMock(return_value=(
        get_fake_response(),
        "gemini",
        DEFAULT_MODEL,
        {"fallback_used": False, "fallback_reason": None},
    ))
    install_chat_mocks(monkeypatch, mock_llm)

    async def fail_cache_write(*args, **kwargs):
        return False

    monkeypatch.setattr(
        chat_route,
        "set_cached_response",
        fail_cache_write,
    )

    try:
        await redis_client.delete(cache_key)

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            response = await client.post(
                "/v1/chat/completions",
                json=get_payload(prompt),
                headers=get_headers(),
            )

        assert response.status_code == 200
        assert response.headers["X-Cache"] == "BYPASS"
        assert mock_llm.await_count == 1

        request_id = response.headers["X-Request-ID"]
        request_ids.append(request_id)

        record = read_telemetry(request_id)
        assert record is not None
        assert record["success"] is True
        assert record["cache_status"] == "BYPASS"
        assert record["provider"] == "gemini"
        assert record["total_tokens"] == 50
        assert record["status_code"] == 200

    finally:
        await redis_client.delete(cache_key)
        delete_telemetry(request_ids)
