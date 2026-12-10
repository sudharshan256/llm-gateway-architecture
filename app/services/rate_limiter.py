
import hashlib
import secrets
import time
import math

from app.core.redis import redis_client


MAX_REQUESTS = 10
WINDOW_SECONDS = 60


RATE_LIMIT_SCRIPT = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local member = ARGV[4]

redis.call(
    "ZREMRANGEBYSCORE",
    key,
    "-inf",
    now - window
)

local count = redis.call("ZCARD", key)
local oldest = redis.call("ZRANGE", key, 0, 0, "WITHSCORES")

if count >= limit then
    return {0, count, tonumber(oldest[2])}
end

redis.call("ZADD", key, now, member)

local new_count = redis.call("ZCARD", key)

redis.call("PEXPIRE", key, window)

return {1, new_count, now}
"""


async def is_request_allowed(client_id: str):
    client_hash = hashlib.sha256(
        client_id.encode("utf-8")
    ).hexdigest()

    redis_key = f"rate_limit:{client_hash}"

    current_time = int(time.time() * 1000)
    window_ms = WINDOW_SECONDS * 1000

    unique_member = f"{current_time}:{secrets.token_hex(8)}"

    result = await redis_client.eval(
        RATE_LIMIT_SCRIPT,
        1,
        redis_key,
        current_time,
        window_ms,
        MAX_REQUESTS,
        unique_member
    )

    allowed = result[0] == 1
    request_count = int(result[1])
    oldest_request = int(result[2])

    remaining = max(0, MAX_REQUESTS - request_count)

    retry_after = 0

    if not allowed:
        retry_after = max(
            1,
            math.ceil(
                (oldest_request + window_ms - current_time) / 1000
            )
        )

    return allowed, remaining, retry_after
