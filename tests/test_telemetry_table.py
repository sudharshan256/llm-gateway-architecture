
from sqlalchemy import inspect

from app.core.database import Base, engine
from app.models.telemetry import RequestTelemetry

def test_create_telemetry_table():

    # Create all registered SQLAlchemy tables
    Base.metadata.create_all(bind=engine)

    # Inspect the PostgreSQL database
    inspector = inspect(engine)

    tables = inspector.get_table_names()

    assert "request_telemetry" in tables

    # Verify important columns
    columns = inspector.get_columns("request_telemetry")

    column_names = [column["name"] for column in columns]

    expected_columns = [
        "id",
        "request_id",
        "timestamp",
        "task_category",
        "task_complexity",
        "provider",
        "model",
        "fallback_used",
        "fallback_reason",
        "cache_status",
        "latency_ms",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "estimated_cost_usd",
        "status_code",
        "success"
    ]

    for column in expected_columns:
        assert column in column_names