
import logging
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Response
from redis.exceptions import RedisError
from starlette.concurrency import run_in_threadpool

from app.core.security import verify_api_key
from app.ml.predict import analyze_prompt
from app.models.schemas import ChatCompletionRequest
from app.services.cache import (
    generate_cache_key,
    get_cached_response,
    set_cached_response,
)
from app.services.cost_calculator import calculate_llm_cost
from app.services.llm import generate_response
from app.services.model_router import select_model
from app.services.rate_limiter import is_request_allowed, MAX_REQUESTS
from app.services.telemetry import record_telemetry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Chat Completions"])


def extract_token_usage(response_data: dict) -> dict:
    usage = response_data.get("usage") or {}

    if not isinstance(usage, dict):
        usage = {}

    def valid_count(value):
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    prompt_tokens = valid_count(usage.get("prompt_tokens"))
    completion_tokens = valid_count(usage.get("completion_tokens"))
    total_tokens = valid_count(usage.get("total_tokens"))

    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }


async def save_request_telemetry(**data):
    try:
        await run_in_threadpool(record_telemetry, **data)
    except Exception:
        logger.exception(
            "Unexpected telemetry recording error. RequestID=%s",
            data.get("request_id"),
        )


@router.post("/v1/chat/completions")
async def chat_completions(
    request: ChatCompletionRequest,
    response: Response,
    api_key: str = Depends(verify_api_key),
):
    request_id = str(uuid4())
    request_start = time.perf_counter()

    response.headers["X-Request-ID"] = request_id

    try:
        allowed, remaining, retry_after = await is_request_allowed(api_key)
    except RedisError:
        logger.exception("Rate limiter unavailable.")
        raise HTTPException(
            status_code=503,
            detail="Rate limiting service temporarily unavailable.",
        )

    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(MAX_REQUESTS),
                "X-RateLimit-Remaining": "0",
            },
        )

    response.headers["X-RateLimit-Limit"] = str(MAX_REQUESTS)
    response.headers["X-RateLimit-Remaining"] = str(remaining)

    messages = [message.model_dump() for message in request.messages]

    user_prompt = "\n".join(
        message.content
        for message in request.messages
        if message.role == "user" and isinstance(message.content, str)
    )

    if not user_prompt.strip():
        raise HTTPException(
            status_code=400,
            detail="At least one non-empty text user message is required.",
        )

    try:
        prediction = analyze_prompt(user_prompt)
    except Exception:
        logger.exception("Prompt analysis failed.")
        raise HTTPException(
            status_code=503,
            detail="Prompt analysis service temporarily unavailable.",
        )

    response.headers["X-Task-Category"] = prediction["task_category"]
    response.headers["X-Category-Confidence"] = str(
        prediction["category_confidence"]
    )
    response.headers["X-Category-Status"] = prediction["category_status"]
    response.headers["X-Task-Complexity"] = prediction["complexity"]
    response.headers["X-Complexity-Confidence"] = str(
        prediction["complexity_confidence"]
    )
    response.headers["X-Complexity-Status"] = prediction["complexity_status"]

    try:
        selected_model = select_model(prediction, request.model)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    response.headers["X-Requested-Model"] = request.model
    response.headers["X-Selected-Model"] = selected_model

    cache_key = generate_cache_key({
        "model": selected_model,
        "messages": messages,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
        "cache_version": "v7",
        "routing_version": "v5",
    })

    telemetry_base = {
        "request_id": request_id,
        "task_category": prediction["task_category"],
        "task_complexity": prediction["complexity"],
    }

    # Cache failures are treated as misses.
    cached_response = await get_cached_response(cache_key)

    if cached_response is not None:
        if not isinstance(cached_response, dict):
            logger.warning("Cache entry is not a valid dictionary.")
            cached_response = None

        else:
            response_data = cached_response.get(
                "response",
                cached_response,
            )

            if not isinstance(response_data, dict):
                logger.warning("Cache entry has invalid response payload.")
                cached_response = None

            else:
                provider = cached_response.get(
                    "_gateway_provider",
                    "unknown",
                )
                model = cached_response.get(
                    "_gateway_model",
                    "unknown",
                )
                fallback_used = cached_response.get(
                    "_gateway_fallback_used",
                    False,
                )
                fallback_reason = cached_response.get(
                    "_gateway_fallback_reason",
                )

                response.headers["X-Cache"] = "HIT"
                response.headers["X-Provider"] = str(provider)
                response.headers["X-Model"] = str(model)
                response.headers["X-Fallback-Used"] = str(
                    bool(fallback_used)
                ).lower()

                if fallback_reason:
                    response.headers["X-Fallback-Reason"] = str(
                        fallback_reason
                    )

                await save_request_telemetry(
                    **telemetry_base,
                    cache_status="HIT",
                    success=True,
                    provider=provider,
                    model=model,
                    fallback_used=bool(fallback_used),
                    fallback_reason=fallback_reason,
                    latency_ms=(
                        time.perf_counter() - request_start
                    ) * 1000,
                    status_code=200,
                    estimated_cost_usd=0.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    total_tokens=0,
                )

                return response_data

    try:
        llm_response, provider, model, failover_metadata = (
            await generate_response(
                messages=messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                prediction=prediction,
                requested_model=request.model,
            )
        )

        response_data = llm_response.model_dump()

    except Exception:
        logger.exception("LLM request failed.")

        await save_request_telemetry(
            **telemetry_base,
            cache_status="MISS",
            success=False,
            latency_ms=(time.perf_counter() - request_start) * 1000,
            status_code=502,
        )

        raise HTTPException(
            status_code=502,
            detail="LLM request failed. Check gateway server logs.",
            headers={"X-Request-ID": request_id},
        )

    response.headers["X-Provider"] = provider
    response.headers["X-Model"] = model
    response.headers["X-Actual-Model"] = model
    response.headers["X-Fallback-Used"] = str(
        failover_metadata["fallback_used"]
    ).lower()

    if failover_metadata["fallback_reason"]:
        response.headers["X-Fallback-Reason"] = str(
            failover_metadata["fallback_reason"]
        )

    cache_data = {
        "response": response_data,
        "_gateway_provider": provider,
        "_gateway_model": model,
        "_gateway_fallback_used": failover_metadata["fallback_used"],
        "_gateway_fallback_reason": failover_metadata["fallback_reason"],
    }

    cache_saved = await set_cached_response(cache_key, cache_data)

    if cache_saved:
        response.headers["X-Cache"] = "MISS"
        cache_status = "MISS"
    else:
        response.headers["X-Cache"] = "BYPASS"
        cache_status = "BYPASS"

    usage = extract_token_usage(response_data)

    estimated_cost = calculate_llm_cost(
        model=model,
        prompt_tokens=usage["prompt_tokens"],
        completion_tokens=usage["completion_tokens"],
    )

    await save_request_telemetry(
        **telemetry_base,
        cache_status=cache_status,
        success=True,
        provider=provider,
        model=model,
        fallback_used=failover_metadata["fallback_used"],
        fallback_reason=failover_metadata["fallback_reason"],
        latency_ms=(time.perf_counter() - request_start) * 1000,
        status_code=200,
        estimated_cost_usd=estimated_cost,
        **usage,
    )

    return response_data
