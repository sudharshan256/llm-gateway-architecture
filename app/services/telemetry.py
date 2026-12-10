
import logging

from sqlalchemy.exc import SQLAlchemyError

from app.core.database import SessionLocal
from app.models.telemetry import RequestTelemetry


logger = logging.getLogger(__name__)


def record_telemetry(
    request_id: str,
    cache_status: str,
    success: bool,
    task_category: str | None = None,
    task_complexity: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    fallback_used: bool = False,
    fallback_reason: str | None = None,
    latency_ms: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    total_tokens: int | None = None,
    estimated_cost_usd: float | None = None,
    status_code: int | None = None
) -> bool:
    """
    Save one gateway request's telemetry to PostgreSQL.

    Returns:
        True  - telemetry successfully saved.
        False - telemetry could not be saved.
    """

    db = SessionLocal()

    try:

        telemetry = RequestTelemetry(
            request_id=request_id,
            cache_status=cache_status,
            success=success,
            task_category=task_category,
            task_complexity=task_complexity,
            provider=provider,
            model=model,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=estimated_cost_usd,
            status_code=status_code
        )

        db.add(telemetry)
        db.commit()

        logger.info(
            "Request telemetry saved. RequestID=%s",
            request_id
        )

        return True

    except SQLAlchemyError:

        db.rollback()

        logger.exception(
            "Failed to save request telemetry. RequestID=%s",
            request_id
        )

        return False

    finally:
        db.close()
