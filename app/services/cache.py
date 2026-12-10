
import hashlib
import json
import logging

from redis.exceptions import RedisError

from app.core.config import settings
from app.core.redis import redis_client

logger = logging.getLogger(__name__)

CACHE_TTL = settings.CACHE_TTL


def generate_cache_key(request_data: dict) -> str:
    normalized_data = json.dumps(
        request_data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    request_hash = hashlib.sha256(
        normalized_data.encode("utf-8")
    ).hexdigest()

    return f"llm_cache:{request_hash}"


async def get_cached_response(cache_key: str) -> dict | None:
    try:
        cached_data = await redis_client.get(cache_key)

        if cached_data is None:
            return None

        parsed = json.loads(cached_data)

        if not isinstance(parsed, dict):
            logger.warning("Invalid cache payload type. Deleting key.")
            await redis_client.delete(cache_key)
            return None

        return parsed

    except (json.JSONDecodeError, TypeError, UnicodeDecodeError):
        logger.warning(
            "Corrupted cache entry. Deleting key: %s",
            cache_key,
        )

        try:
            await redis_client.delete(cache_key)
        except RedisError:
            logger.exception("Could not delete corrupted cache entry.")

        return None

    except RedisError:
        logger.exception(
            "Redis cache read failed. Continuing without cache."
        )
        return None


async def set_cached_response(
    cache_key: str,
    response_data: dict,
    ttl: int = CACHE_TTL,
) -> bool:
    try:
        serialized = json.dumps(
            response_data,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        result = await redis_client.set(
            cache_key,
            serialized,
            ex=ttl,
        )

        return bool(result)

    except (TypeError, ValueError):
        logger.exception("Cache response could not be serialized.")
        return False

    except RedisError:
        logger.exception(
            "Redis cache write failed. Returning the LLM response uncached."
        )
        return False
