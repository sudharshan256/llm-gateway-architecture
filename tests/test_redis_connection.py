import pytest

from app.core.redis import (
    redis_client,
    check_redis_connection,
    close_redis_connection
)


@pytest.mark.asyncio
async def test_redis_connection():
    result = await check_redis_connection()

    assert result is True

    await close_redis_connection()
