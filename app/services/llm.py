
import logging

from litellm import acompletion

from app.core.config import settings

from app.services.model_router import (
    select_model,
    GEMINI_MODEL,
    GROQ_MODEL,
    CLOUDFLARE_MODEL,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = GEMINI_MODEL
FALLBACK_MODEL = GROQ_MODEL

CLOUDFLARE_API_BASE = (
    "https://api.cloudflare.com/client/v4/accounts/"
    "{account_id}/ai/v1"
)

TRANSIENT_STATUS_CODES = {
    408, 425, 429, 500, 502, 503, 504, 529
}

TRANSIENT_EXCEPTION_NAMES = {
    "ServiceUnavailableError",
    "RateLimitError",
    "InternalServerError",
    "Timeout",
    "TimeoutError",
    "APITimeoutError",
    "APIConnectionError",
    "ConnectionError",
}

PROVIDER_CONFIG = {
    "gemini": {
        "model": GEMINI_MODEL,
        "get_api_key": lambda: settings.GEMINI_API_KEY,
    },
    "groq": {
        "model": GROQ_MODEL,
        "get_api_key": lambda: settings.GROQ_API_KEY,
    },
    "cloudflare": {
        "model": CLOUDFLARE_MODEL,
        "get_api_key": lambda: settings.CLOUDFLARE_API_TOKEN,
    },
}


def get_error_status(error: Exception):
    """Extract HTTP status code from a provider exception."""

    status_code = getattr(error, "status_code", None)

    if status_code is None:
        status_code = getattr(error, "status", None)

    if status_code is None:
        error_response = getattr(error, "response", None)

        if error_response is not None:
            status_code = getattr(
                error_response,
                "status_code",
                None,
            )

    try:
        return int(status_code) if status_code is not None else None
    except (TypeError, ValueError):
        return None


def should_fallback(error: Exception) -> bool:
    """Only retry errors that are likely to be temporary."""

    status_code = get_error_status(error)

    if status_code is not None:
        return status_code in TRANSIENT_STATUS_CODES

    exception_names = {
        cls.__name__
        for cls in type(error).__mro__
    }

    return bool(
        exception_names.intersection(TRANSIENT_EXCEPTION_NAMES)
    )


def get_provider_order(selected_model: str) -> list[str]:
    """Return the selected provider first, followed by alternatives."""

    provider_by_model = {
        GEMINI_MODEL: "gemini",
        GROQ_MODEL: "groq",
        CLOUDFLARE_MODEL: "cloudflare",
    }

    selected_provider = provider_by_model.get(selected_model)

    if selected_provider is None:
        raise ValueError(
            f"Unsupported model selected: {selected_model}"
        )

    all_providers = [
        "gemini",
        "groq",
        "cloudflare",
    ]

    return [
        selected_provider,
        *[
            provider
            for provider in all_providers
            if provider != selected_provider
        ],
    ]


async def call_provider(
    provider: str,
    messages: list[dict],
    temperature: float,
    max_tokens: int,
):
    """Execute a request against a specific provider."""

    config = PROVIDER_CONFIG[provider]
    api_key = config["get_api_key"]()

    if not api_key:
        raise ValueError(
            f"{provider.capitalize()} API credentials are missing."
        )

    kwargs = {
        "model": config["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "api_key": api_key,
        "timeout": settings.PROVIDER_TIMEOUT_SECONDS,
    }

    if provider == "cloudflare":
        if not settings.CLOUDFLARE_ACCOUNT_ID:
            raise ValueError(
                "Cloudflare account ID is missing."
            )

        kwargs["api_base"] = CLOUDFLARE_API_BASE.format(
            account_id=settings.CLOUDFLARE_ACCOUNT_ID
        )

    return await acompletion(**kwargs)


def get_failure_reason(
    provider: str,
    error: Exception,
    legacy_mode: bool,
) -> str:
    """Build a safe diagnostic reason without exposing credentials."""

    error_type = type(error).__name__
    status_code = get_error_status(error)

    if legacy_mode:
        reason = error_type
    else:
        reason = f"{provider}: {error_type}"

    if status_code is not None:
        reason += f" (HTTP {status_code})"

    return reason


async def generate_response(
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 500,
    prediction: dict | None = None,
    requested_model: str = "auto",
):
    """
    Generate a response using intelligent model routing.

    Explicit model selection determines the primary provider.
    Other providers remain available as failover alternatives.

    Returns:
        response,
        provider,
        model,
        failover_metadata
    """

    # 1. Determine provider priority.

    legacy_mode = prediction is None and requested_model == "auto"

    if legacy_mode:
        provider_order = [
            "gemini",
            "groq",
        ]
    else:
        selected_model = select_model(
            prediction or {},
            requested_model,
        )

        provider_order = get_provider_order(selected_model)

    # 2. Prepare metadata.

    failover_metadata = {
        "fallback_used": False,
        "fallback_reason": None,
    }

    failures = []
    attempted_provider = False

    # 3. Attempt providers in priority order.

    for index, provider in enumerate(provider_order):

        config = PROVIDER_CONFIG[provider]
        model = config["model"]
        api_key = config["get_api_key"]()

        # Skip providers without credentials.

        if not api_key:
            reason = f"{provider}_credentials_missing"
            failures.append(reason)

            logger.warning(
                "Skipping provider: credentials missing. Provider=%s",
                provider,
            )

            if index < len(provider_order) - 1:
                failover_metadata["fallback_used"] = True

                if failover_metadata["fallback_reason"] is None:
                    failover_metadata["fallback_reason"] = reason

            continue

        # Cloudflare also requires an account ID.

        if (
            provider == "cloudflare"
            and not settings.CLOUDFLARE_ACCOUNT_ID
        ):
            reason = "cloudflare_account_id_missing"
            failures.append(reason)

            logger.warning(
                "Skipping Cloudflare: account ID missing."
            )

            if index < len(provider_order) - 1:
                failover_metadata["fallback_used"] = True

                if failover_metadata["fallback_reason"] is None:
                    failover_metadata["fallback_reason"] = reason

            continue

        # Reaching another provider means failover occurred.

        if attempted_provider:
            failover_metadata["fallback_used"] = True

        attempted_provider = True

        try:
            response = await call_provider(
                provider=provider,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )

            logger.info(
                "LLM request succeeded. "
                "Provider=%s Model=%s FallbackUsed=%s",
                provider,
                model,
                failover_metadata["fallback_used"],
            )

            return (
                response,
                provider,
                model,
                failover_metadata,
            )

        except Exception as error:

            error_type = type(error).__name__
            status_code = get_error_status(error)

            logger.warning(
                "Provider request failed. "
                "Provider=%s ErrorType=%s StatusCode=%s",
                provider,
                error_type,
                status_code,
            )

            # Permanent errors should not trigger another provider.

            if not should_fallback(error):
                logger.exception(
                    "Non-retryable provider error. Provider=%s",
                    provider,
                )
                raise

            reason = get_failure_reason(
                provider,
                error,
                legacy_mode,
            )

            failures.append(reason)

            # Preserve the first reason for failover.

            if (
                index < len(provider_order) - 1
                and failover_metadata["fallback_reason"] is None
            ):
                failover_metadata["fallback_reason"] = reason

            if index < len(provider_order) - 1:
                failover_metadata["fallback_used"] = True

    # 4. Handle exhausted providers.

    if not attempted_provider:
        raise RuntimeError(
            "No configured LLM provider is available."
        )

    logger.error(
        "All available LLM providers failed. Failures=%s",
        failures,
    )

    if legacy_mode:
        raise RuntimeError(
            "Both LLM providers failed. "
            "Check server logs for diagnostic details."
        )

    raise RuntimeError(
        "All available LLM providers failed. "
        "Check server logs for diagnostic details."
    )
