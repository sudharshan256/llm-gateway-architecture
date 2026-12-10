
import json
import uuid

import pytest
from redis.exceptions import RedisError

import app.services.cache as cache_service

from app.services.cache import (
    generate_cache_key,
    get_cached_response,
    set_cached_response,
)


@pytest.mark.asyncio
async def test_cache_storage_and_retrieval():
    cache_key = f"test_cache:{uuid.uuid4()}"

    sample_response = {
        "model": "test-model",
        "response": "Hello from Redis!",
    }

    try:
        assert await get_cached_response(cache_key) is None

        stored = await set_cached_response(
            cache_key,
            sample_response,
            ttl=60,
        )
        assert stored is True

        retrieved = await get_cached_response(cache_key)
        assert retrieved == sample_response

    finally:
        await cache_service.redis_client.delete(cache_key)


@pytest.mark.asyncio
async def test_cache_get_failure_returns_miss(monkeypatch):
    class FailingRedis:
        async def get(self, key):
            raise RedisError("Redis connection failed")

    monkeypatch.setattr(
        cache_service,
        "redis_client",
        FailingRedis(),
    )

    result = await get_cached_response("test_key")
    assert result is None


@pytest.mark.asyncio
async def test_cache_set_failure_returns_false(monkeypatch):
    class FailingRedis:
        async def set(self, key, value, ex):
            raise RedisError("Redis connection failed")

    monkeypatch.setattr(
        cache_service,
        "redis_client",
        FailingRedis(),
    )

    result = await set_cached_response(
        "test_key",
        {"response": "Hello"},
    )
    assert result is False


@pytest.mark.asyncio
async def test_corrupt_cache_payload_is_treated_as_miss(monkeypatch):
    class CorruptRedis:
        deleted_keys = []

        async def get(self, key):
            return "{invalid-json"

        async def delete(self, key):
            self.deleted_keys.append(key)

    fake_redis = CorruptRedis()

    monkeypatch.setattr(
        cache_service,
        "redis_client",
        fake_redis,
    )

    result = await get_cached_response("corrupt_key")

    assert result is None
    assert "corrupt_key" in fake_redis.deleted_keys


def test_cache_key_generation():
    request_one = {
        "model": "gemini",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.7,
    }

    request_two = {
        "temperature": 0.7,
        "messages": [{"content": "Hello", "role": "user"}],
        "model": "gemini",
    }

    request_three = {
        "model": "openai",
        "messages": [{"role": "user", "content": "Hello"}],
        "temperature": 0.7,
    }

    key_one = generate_cache_key(request_one)
    key_two = generate_cache_key(request_two)
    key_three = generate_cache_key(request_three)

    assert key_one == key_two
    assert key_one != key_three
    assert len(key_one.split(":")[1]) == 64
