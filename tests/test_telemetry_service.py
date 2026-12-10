
from uuid import uuid4

from app.core.database import SessionLocal
from app.models.telemetry import RequestTelemetry
from app.services.telemetry import record_telemetry


def test_record_telemetry():

    request_id = str(uuid4())

    result = record_telemetry(
        request_id=request_id,
        cache_status="MISS",
        success=True,
        task_category="coding",
        task_complexity="complex",
        provider="gemini",
        model="gemini/gemini-2.5-flash",
        fallback_used=False,
        latency_ms=1250.5,
        prompt_tokens=100,
        completion_tokens=200,
        total_tokens=300,
        status_code=200
    )

    assert result is True

    db = SessionLocal()

    try:
        record = (
            db.query(RequestTelemetry)
            .filter(
                RequestTelemetry.request_id == request_id
            )
            .first()
        )

        assert record is not None
        assert record.provider == "gemini"
        assert record.total_tokens == 300
        assert record.cache_status == "MISS"
        assert record.success is True

        # Remove the test record
        db.delete(record)
        db.commit()

    finally:
        db.close()
