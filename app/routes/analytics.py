
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Query
from sqlalchemy import case, func, or_
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import verify_dashboard_access
from app.models.telemetry import RequestTelemetry

router = APIRouter(
    prefix="/analytics",
    tags=["Analytics"],
    dependencies=[Depends(verify_dashboard_access)],
)


def get_period_start(days: int):
    return datetime.now(timezone.utc) - timedelta(days=days)


def provider_call_filter():
    """
    MISS and BYPASS mean the request went through the provider path.
    HIT means the response came from Redis.
    """
    return RequestTelemetry.cache_status.in_(["MISS", "BYPASS"])


@router.get("/overview")
def get_overview(
    db: Session = Depends(get_db),
    days: int = Query(default=7, ge=1, le=365),
):
    since = get_period_start(days)

    result = db.query(
        func.count(RequestTelemetry.id).label("total_requests"),
        func.sum(
            case((RequestTelemetry.success.is_(True), 1), else_=0)
        ).label("successful"),
        func.sum(
            case((RequestTelemetry.success.is_(False), 1), else_=0)
        ).label("failed"),
        func.avg(RequestTelemetry.latency_ms).label("average_latency_ms"),
        func.sum(
            case(
                (
                    provider_call_filter(),
                    RequestTelemetry.total_tokens,
                ),
                else_=0,
            )
        ).label("total_tokens"),
        func.sum(
            case(
                (
                    provider_call_filter(),
                    RequestTelemetry.estimated_cost_usd,
                ),
                else_=None,
            )
        ).label("estimated_cost_usd"),
    ).filter(
        RequestTelemetry.timestamp >= since
    ).first()

    total = result.total_requests or 0
    successful = result.successful or 0

    return {
        "period_days": days,
        "total_requests": total,
        "successful_requests": successful,
        "failed_requests": result.failed or 0,
        "success_rate_percent": (
            round(successful / total * 100, 2) if total else 0
        ),
        "average_latency_ms": (
            round(float(result.average_latency_ms), 2)
            if result.average_latency_ms is not None
            else None
        ),
        "total_tokens": result.total_tokens or 0,
        "estimated_cost_usd": (
            round(float(result.estimated_cost_usd), 8)
            if result.estimated_cost_usd is not None
            else None
        ),
    }


@router.get("/providers")
def get_provider_analytics(
    db: Session = Depends(get_db),
    days: int = Query(default=7, ge=1, le=365),
):
    since = get_period_start(days)

    rows = db.query(
        RequestTelemetry.provider,
        func.count(RequestTelemetry.id).label("requests"),
        func.sum(
            case((RequestTelemetry.success.is_(True), 1), else_=0)
        ).label("successful"),
        func.avg(RequestTelemetry.latency_ms).label("average_latency_ms"),
        func.sum(RequestTelemetry.total_tokens).label("total_tokens"),
        func.sum(RequestTelemetry.estimated_cost_usd).label(
            "estimated_cost_usd"
        ),
    ).filter(
        RequestTelemetry.timestamp >= since,
        RequestTelemetry.provider.isnot(None),
        provider_call_filter(),
    ).group_by(
        RequestTelemetry.provider
    ).all()

    return {
        "period_days": days,
        "providers": [
            {
                "provider": row.provider,
                "requests": row.requests,
                "successful_requests": row.successful or 0,
                "failed_requests": row.requests - (row.successful or 0),
                "average_latency_ms": (
                    round(float(row.average_latency_ms), 2)
                    if row.average_latency_ms is not None
                    else None
                ),
                "total_tokens": row.total_tokens or 0,
                "estimated_cost_usd": (
                    round(float(row.estimated_cost_usd), 8)
                    if row.estimated_cost_usd is not None
                    else None
                ),
            }
            for row in rows
        ],
    }


@router.get("/cache")
def get_cache_analytics(
    db: Session = Depends(get_db),
    days: int = Query(default=7, ge=1, le=365),
):
    since = get_period_start(days)

    rows = db.query(
        RequestTelemetry.cache_status,
        func.count(RequestTelemetry.id).label("requests"),
    ).filter(
        RequestTelemetry.timestamp >= since
    ).group_by(
        RequestTelemetry.cache_status
    ).all()

    counts = {
        row.cache_status: row.requests
        for row in rows
    }

    hits = counts.get("HIT", 0)
    misses = counts.get("MISS", 0)
    bypasses = counts.get("BYPASS", 0)
    total = sum(counts.values())

    return {
        "period_days": days,
        "total_requests": total,
        "cache_hits": hits,
        "cache_misses": misses,
        "other_cache_statuses": {
            status: count
            for status, count in counts.items()
            if status not in ("HIT", "MISS")
        },
        "cache_hit_rate_percent": (
            round(hits / total * 100, 2) if total else 0
        ),
        "cache_bypasses": bypasses,
    }


@router.get("/costs")
def get_cost_analytics(
    db: Session = Depends(get_db),
    days: int = Query(default=7, ge=1, le=365),
):
    since = get_period_start(days)

    result = db.query(
        func.sum(RequestTelemetry.prompt_tokens).label("prompt_tokens"),
        func.sum(
            RequestTelemetry.completion_tokens
        ).label("completion_tokens"),
        func.sum(RequestTelemetry.total_tokens).label("total_tokens"),
        func.sum(
            RequestTelemetry.estimated_cost_usd
        ).label("estimated_cost_usd"),
        func.count(
            RequestTelemetry.estimated_cost_usd
        ).label("priced_requests"),
    ).filter(
        RequestTelemetry.timestamp >= since,
        provider_call_filter(),
    ).first()

    return {
        "period_days": days,
        "prompt_tokens": result.prompt_tokens or 0,
        "completion_tokens": result.completion_tokens or 0,
        "total_tokens": result.total_tokens or 0,
        "estimated_cost_usd": (
            round(float(result.estimated_cost_usd), 8)
            if result.estimated_cost_usd is not None
            else None
        ),
        "requests_with_known_cost": result.priced_requests or 0,
    }


@router.get("/routing")
def get_routing_analytics(
    db: Session = Depends(get_db),
    days: int = Query(default=7, ge=1, le=365),
):
    since = get_period_start(days)

    complexity_rows = db.query(
        RequestTelemetry.task_complexity,
        func.count(RequestTelemetry.id).label("requests"),
    ).filter(
        RequestTelemetry.timestamp >= since,
        RequestTelemetry.task_complexity.isnot(None),
    ).group_by(
        RequestTelemetry.task_complexity
    ).all()

    provider_calls = db.query(
        func.count(RequestTelemetry.id)
    ).filter(
        RequestTelemetry.timestamp >= since,
        provider_call_filter(),
    ).scalar() or 0

    fallback_count = db.query(
        func.count(RequestTelemetry.id)
    ).filter(
        RequestTelemetry.timestamp >= since,
        provider_call_filter(),
        RequestTelemetry.fallback_used.is_(True),
    ).scalar() or 0

    return {
        "period_days": days,
        "complexity_distribution": {
            row.task_complexity: row.requests
            for row in complexity_rows
        },
        "fallback_requests": fallback_count,
        "fallback_rate_percent": (
            round(fallback_count / provider_calls * 100, 2)
            if provider_calls
            else 0
        ),
    }
