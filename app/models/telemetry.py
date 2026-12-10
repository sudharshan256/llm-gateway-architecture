
from datetime import datetime, timezone
from app.services.cost_calculator import calculate_llm_cost
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Integer,
    String,
    Text
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class RequestTelemetry(Base):

    __tablename__ = "request_telemetry"

    # Unique database record ID
    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True
    )

    # Request identification
    request_id: Mapped[str] = mapped_column(
        String(36),
        unique=True,
        nullable=False,
        index=True
    )

    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
        index=True
    )

    # ML classification information
    task_category: Mapped[str | None] = mapped_column(
        String(100),
        nullable=True
    )

    task_complexity: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True
    )

    # Provider and model information
    provider: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True
    )

    model: Mapped[str | None] = mapped_column(
        String(150),
        nullable=True
    )

    # Failover information
    fallback_used: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False
    )

    fallback_reason: Mapped[str | None] = mapped_column(
        Text,
        nullable=True
    )

    # Cache information
    cache_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False
    )

    # Performance information
    latency_ms: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    # Token usage
    prompt_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    completion_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    total_tokens: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    # Cost estimation
    estimated_cost_usd: Mapped[float | None] = mapped_column(
        Float,
        nullable=True
    )

    # Request outcome
    status_code: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True
    )

    success: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False
    )
