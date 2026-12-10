
import pytest

from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.main import app
from app.core.config import settings
from app.models.schemas import ChatCompletionRequest


@pytest.mark.asyncio
async def test_chat_rejects_missing_api_key(monkeypatch):
    monkeypatch.setattr(
        settings,
        "GATEWAY_API_KEY",
        "test-gateway-key",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"}
                ]
            },
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_chat_rejects_invalid_api_key(monkeypatch):
    monkeypatch.setattr(
        settings,
        "GATEWAY_API_KEY",
        "test-gateway-key",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"}
                ]
            },
            headers={"X-API-Key": "wrong-key"},
        )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_chat_authentication_unconfigured_returns_503(monkeypatch):
    monkeypatch.setattr(
        settings,
        "GATEWAY_API_KEY",
        None,
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": "Hello"}
                ]
            },
            headers={"X-API-Key": "some-key"},
        )

    assert response.status_code == 503


@pytest.mark.asyncio
async def test_dashboard_requires_basic_authentication(monkeypatch):
    monkeypatch.setattr(
        settings,
        "DASHBOARD_USERNAME",
        "test-admin",
    )
    monkeypatch.setattr(
        settings,
        "DASHBOARD_PASSWORD",
        "test-password",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get("/dashboard")

    assert response.status_code == 401
    assert response.headers.get("www-authenticate", "").startswith("Basic")


@pytest.mark.asyncio
async def test_dashboard_accepts_valid_basic_authentication(monkeypatch):
    monkeypatch.setattr(
        settings,
        "DASHBOARD_USERNAME",
        "test-admin",
    )
    monkeypatch.setattr(
        settings,
        "DASHBOARD_PASSWORD",
        "test-password",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/dashboard",
            auth=("test-admin", "test-password"),
        )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_dashboard_rejects_invalid_basic_authentication(monkeypatch):
    monkeypatch.setattr(
        settings,
        "DASHBOARD_USERNAME",
        "test-admin",
    )
    monkeypatch.setattr(
        settings,
        "DASHBOARD_PASSWORD",
        "test-password",
    )

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        response = await client.get(
            "/dashboard",
            auth=("test-admin", "wrong-password"),
        )

    assert response.status_code == 401


def test_chat_schema_accepts_valid_request():
    request = ChatCompletionRequest(
        messages=[
            {"role": "user", "content": "Explain Python."}
        ]
    )

    assert request.model == "auto"
    assert request.temperature == 0.7
    assert request.max_tokens == 500


def test_chat_schema_rejects_empty_messages():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(messages=[])


def test_chat_schema_rejects_too_many_messages():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[
                {"role": "user", "content": f"Message {index}"}
                for index in range(41)
            ]
        )


def test_chat_schema_rejects_invalid_temperature():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[
                {"role": "user", "content": "Hello"}
            ],
            temperature=5,
        )


def test_chat_schema_rejects_unsupported_model():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="unsupported/model",
            messages=[
                {"role": "user", "content": "Hello"}
            ],
        )


def test_chat_schema_rejects_excessive_message_content():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[
                {
                    "role": "user",
                    "content": "x" * 20001,
                }
            ]
        )


def test_chat_schema_rejects_excessive_total_content():
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            messages=[
                {
                    "role": "user",
                    "content": "x" * 20000,
                }
                for _ in range(6)
            ]
        )
