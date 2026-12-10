
import pytest
import uuid

from app.services.rate_limiter import is_request_allowed


@pytest.mark.asyncio
async def test_rate_limit():

    client_id = f"test-client-{uuid.uuid4()}"

    # First 10 requests should be allowed
    for i in range(10):
        allowed, remaining, retry_after = await is_request_allowed(client_id)

        assert allowed is True
        assert remaining == 9 - i
        assert retry_after == 0

    # 11th request should be rejected
    allowed, remaining, retry_after = await is_request_allowed(client_id)

    assert allowed is False
    assert remaining == 0
    assert 1 <= retry_after <= 60
