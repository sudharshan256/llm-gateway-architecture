
"""
LLM Gateway - Release Verification
Run:
    python verify_release.py
    python verify_release.py --offline
    python verify_release.py --skip-pytest
"""

import argparse
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

import httpx
from dotenv import dotenv_values


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parent
ENV_FILE = ROOT / ".env"

file_env = dotenv_values(ENV_FILE) if ENV_FILE.exists() else {}


def config(*names, default=None):
    for name in names:
        value = os.environ.get(name) or file_env.get(name)
        if value:
            return value
    return default


BASE_URL = os.getenv("GATEWAY_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_KEY = config("GATEWAY_API_KEY", "API_KEY")
DASHBOARD_USERNAME = config("DASHBOARD_USERNAME")
DASHBOARD_PASSWORD = config("DASHBOARD_PASSWORD")
REDIS_URL = config("REDIS_URL", default="redis://localhost:6379/0")
DATABASE_URL = config("DATABASE_URL")


# ---------------------------------------------------------
# Result tracking
# ---------------------------------------------------------

results = []


def record(name, status, detail=""):
    results.append((name, status, detail))
    symbol = {
        "PASS": "[PASS]",
        "FAIL": "[FAIL]",
        "SKIP": "[SKIP]",
    }.get(status, "[INFO]")

    print(f"{symbol} {name}")
    if detail:
        print(f"       {detail}")


def passed(name, detail=""):
    record(name, "PASS", detail)


def failed(name, detail=""):
    record(name, "FAIL", detail)


def skipped(name, detail=""):
    record(name, "SKIP", detail)


# ---------------------------------------------------------
# HTTP helpers
# ---------------------------------------------------------

client = httpx.Client(
    base_url=BASE_URL,
    timeout=60,
    follow_redirects=True,
)


def request(method, path, **kwargs):
    return client.request(method, path, **kwargs)


# ---------------------------------------------------------
# Application checks
# ---------------------------------------------------------

def check_application(offline=False):
    print("\n=== APPLICATION ===")

    try:
        response = request("GET", "/health/live")
        if response.status_code == 200:
            passed("Application liveness", str(response.status_code))
        else:
            failed("Application liveness", str(response.status_code))
    except Exception as exc:
        failed("Application liveness", str(exc))
        return False

    try:
        response = request("GET", "/health/ready")
        if response.status_code == 200:
            passed("Application readiness", str(response.status_code))
        else:
            failed(
                "Application readiness",
                f"HTTP {response.status_code}: {response.text[:200]}",
            )
    except Exception as exc:
        failed("Application readiness", str(exc))

    try:
        response = request("GET", "/openapi.json")
        data = response.json()
        paths = data.get("paths", {})

        expected = [
            "/v1/chat/completions",
            "/analytics/overview",
            "/analytics/providers",
            "/analytics/cache",
            "/analytics/costs",
            "/analytics/routing",
        ]

        missing = [path for path in expected if path not in paths]

        if not missing:
            passed("Required API routes", f"{len(expected)} routes found")
        else:
            failed("Required API routes", f"Missing: {missing}")

    except Exception as exc:
        failed("OpenAPI discovery", str(exc))

    return True


# ---------------------------------------------------------
# Redis checks
# ---------------------------------------------------------

def check_redis():
    print("\n=== REDIS ===")

    try:
        import redis

        connection = redis.Redis.from_url(
            REDIS_URL,
            socket_connect_timeout=5,
            socket_timeout=5,
            decode_responses=True,
        )

        connection.ping()
        passed("Redis connection")

        test_key = f"llm_gateway_release_test:{uuid.uuid4().hex}"
        connection.setex(test_key, 30, "verification_ok")

        value = connection.get(test_key)

        if value == "verification_ok":
            passed("Redis write/read")
        else:
            failed("Redis write/read", "Unexpected returned value")

        connection.delete(test_key)
        connection.close()

    except Exception as exc:
        failed("Redis verification", str(exc))


# ---------------------------------------------------------
# PostgreSQL checks
# ---------------------------------------------------------

def check_database():
    print("\n=== POSTGRESQL ===")

    if not DATABASE_URL:
        skipped("PostgreSQL connection", "DATABASE_URL is not configured")
        return

    try:
        from sqlalchemy import create_engine, text, inspect

        engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5},
        )

        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))

        passed("PostgreSQL connection")

        inspector = inspect(engine)
        tables = inspector.get_table_names()

        try:
            from app.models.telemetry import RequestTelemetry
            expected_table = RequestTelemetry.__tablename__
        except Exception:
            expected_table = "telemetry"

        if expected_table in tables:
            passed("Telemetry table exists", expected_table)
        else:
            failed(
                "Telemetry table exists",
                f"Expected {expected_table}; found {tables}",
            )

        engine.dispose()

    except Exception as exc:
        failed("PostgreSQL verification", str(exc))


# ---------------------------------------------------------
# Authentication checks
# ---------------------------------------------------------

def check_authentication():
    print("\n=== AUTHENTICATION ===")

    if not API_KEY:
        skipped("Gateway API key checks", "GATEWAY_API_KEY is not configured")
    else:
        endpoint = "/v1/chat/completions"

        try:
            response = request(
                "POST",
                endpoint,
                json={"messages": [{"role": "user", "content": "test"}]},
            )

            if response.status_code == 401:
                passed("Missing API key rejected")
            else:
                failed(
                    "Missing API key rejected",
                    f"Expected 401, got {response.status_code}",
                )

            response = request(
                "POST",
                endpoint,
                headers={"X-API-Key": "invalid-verification-key"},
                json={"messages": [{"role": "user", "content": "test"}]},
            )

            if response.status_code == 401:
                passed("Invalid API key rejected")
            else:
                failed(
                    "Invalid API key rejected",
                    f"Expected 401, got {response.status_code}",
                )

        except Exception as exc:
            failed("API key verification", str(exc))

    if not DASHBOARD_USERNAME or not DASHBOARD_PASSWORD:
        skipped("Dashboard authentication", "Dashboard credentials not configured")
        return

    try:
        response = request("GET", "/dashboard")

        if response.status_code == 401:
            passed("Dashboard rejects unauthenticated access")
        else:
            failed(
                "Dashboard rejects unauthenticated access",
                f"Expected 401, got {response.status_code}",
            )

        response = request(
            "GET",
            "/dashboard",
            auth=(DASHBOARD_USERNAME, DASHBOARD_PASSWORD),
        )

        if response.status_code == 200:
            passed("Dashboard accepts valid credentials")
        else:
            failed(
                "Dashboard valid credentials",
                f"HTTP {response.status_code}",
            )

    except Exception as exc:
        failed("Dashboard authentication", str(exc))


# ---------------------------------------------------------
# Analytics checks
# ---------------------------------------------------------

def check_analytics():
    print("\n=== ANALYTICS ===")

    if not DASHBOARD_USERNAME or not DASHBOARD_PASSWORD:
        skipped("Analytics endpoints", "Dashboard credentials not configured")
        return

    endpoints = [
        "/analytics/overview",
        "/analytics/providers",
        "/analytics/cache",
        "/analytics/costs",
        "/analytics/routing",
    ]

    for endpoint in endpoints:
        try:
            response = request("GET", endpoint)

            if response.status_code == 401:
                passed(f"{endpoint} rejects unauthenticated access")
            else:
                failed(
                    f"{endpoint} authentication",
                    f"Expected 401, got {response.status_code}",
                )

            response = request(
                "GET",
                endpoint,
                auth=(DASHBOARD_USERNAME, DASHBOARD_PASSWORD),
            )

            if response.status_code == 200:
                passed(f"{endpoint} responds")
            else:
                failed(
                    f"{endpoint} response",
                    f"HTTP {response.status_code}: {response.text[:150]}",
                )

        except Exception as exc:
            failed(endpoint, str(exc))


# ---------------------------------------------------------
# Chat validation and real provider checks
# ---------------------------------------------------------

def check_chat_validation():
    print("\n=== CHAT VALIDATION ===")

    if not API_KEY:
        skipped("Chat validation", "Gateway API key not configured")
        return

    headers = {"X-API-Key": API_KEY}

    try:
        response = request(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json={
                "messages": [{"role": "user", "content": "validation test"}],
                "temperature": 5,
            },
        )

        if response.status_code == 422:
            passed("Invalid temperature rejected")
        else:
            failed(
                "Invalid temperature rejected",
                f"Expected 422, got {response.status_code}",
            )

    except Exception as exc:
        failed("Chat validation", str(exc))


def check_live_model_routing(offline=False):
    """Verify live automatic model selection against ML predictions."""

    print("\n=== LIVE MODEL ROUTING ===")

    if offline:
        skipped("Live automatic model routing", "Offline mode")
        return

    if not API_KEY:
        skipped("Live automatic model routing", "Gateway API key not configured")
        return

    import uuid

    headers = {"X-API-Key": API_KEY}

    expected_models = {
        "simple": "gemini/gemini-2.5-flash",
        "moderate": "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
        "complex": "groq/openai/gpt-oss-120b",
        "advanced": "groq/openai/gpt-oss-120b",
    }

    prompts = [
        "What is the capital of Australia?",
        "Explain the differences between SQL and NoSQL databases.",
        "Design a scalable backend architecture for a high-traffic application.",
        "Analyze a distributed system failure involving cascading dependencies, "
        "data consistency, recovery strategies, and performance trade-offs.",
    ]

    for index, prompt in enumerate(prompts, 1):
        unique_prompt = f"{prompt} Reference: {uuid.uuid4().hex}"

        try:
            response = request(
                "POST",
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "auto",
                    "messages": [
                        {"role": "user", "content": unique_prompt}
                    ],
                    "temperature": 0,
                    "max_tokens": 8,
                },
            )

            requested = response.headers.get("X-Requested-Model")
            selected = response.headers.get("X-Selected-Model")
            complexity = response.headers.get("X-Task-Complexity")
            confidence_status = response.headers.get(
                "X-Complexity-Status"
            )

            if not all([requested, selected, complexity, confidence_status]):
                failed(
                    f"Automatic routing request {index}",
                    f"Missing routing headers; HTTP {response.status_code}",
                )
                continue

            if requested != "auto":
                failed(
                    f"Automatic routing request {index}",
                    f"Expected requested model 'auto', got '{requested}'",
                )
                continue

            if confidence_status != "high":
                expected = "gemini/gemini-2.5-flash"
            else:
                expected = expected_models.get(
                    complexity,
                    "gemini/gemini-2.5-flash",
                )

            if selected == expected:
                passed(
                    f"Automatic routing request {index}",
                    f"{complexity}/{confidence_status} -> {selected} "
                    f"(HTTP {response.status_code})",
                )
            else:
                failed(
                    f"Automatic routing request {index}",
                    f"Predicted {complexity}/{confidence_status}; "
                    f"expected {expected}, got {selected}",
                )

        except Exception as exc:
            failed(
                f"Automatic routing request {index}",
                str(exc),
            )

def check_explicit_model_selection(offline=False):
    """Verify explicit selection of each supported model."""

    print("\n=== EXPLICIT MODEL SELECTION ===")

    if offline:
        skipped("Explicit model selection", "Offline mode")
        return

    if not API_KEY:
        skipped(
            "Explicit model selection",
            "Gateway API key not configured",
        )
        return

    import uuid

    headers = {"X-API-Key": API_KEY}

    models = [
        "gemini/gemini-2.5-flash",
        "groq/openai/gpt-oss-120b",
        "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
    ]

    for index, model in enumerate(models, 1):
        try:
            response = request(
                "POST",
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                f"Reply with the word OK. "
                                f"Reference: {uuid.uuid4().hex}"
                            ),
                        }
                    ],
                    "temperature": 0,
                    "max_tokens": 8,
                },
            )

            requested = response.headers.get("X-Requested-Model")
            selected = response.headers.get("X-Selected-Model")

            if requested == model and selected == model:
                passed(
                    f"Explicit model selection {index}",
                    f"{model} preserved by gateway",
                )
            else:
                failed(
                    f"Explicit model selection {index}",
                    f"Requested={requested}; Selected={selected}; "
                    f"Expected={model}",
                )

            if response.status_code == 200:
                passed(
                    f"Explicit provider response {index}",
                    f"{model}; HTTP 200",
                )
            else:
                failed(
                    f"Explicit provider response {index}",
                    f"{model}; HTTP {response.status_code}; "
                    f"{response.text[:250]}",
                )

        except Exception as exc:
            failed(
                f"Explicit model selection {index}",
                str(exc),
            )

def check_telemetry_record(request_id, expected_cache_status):
    """Verify the telemetry row created by a real API request."""

    if not DATABASE_URL:
        skipped(
            f"Telemetry record ({expected_cache_status})",
            "DATABASE_URL is not configured",
        )
        return

    if not request_id:
        failed(
            f"Telemetry record ({expected_cache_status})",
            "Response did not contain X-Request-ID",
        )
        return

    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5},
        )

        row = None

        # Allow a short time for the request transaction to become visible.
        for attempt in range(5):
            with engine.connect() as connection:
                result = connection.execute(
                    text("""
                        SELECT request_id, provider, model, cache_status,
                               prompt_tokens, completion_tokens, total_tokens,
                               estimated_cost_usd, status_code, success
                        FROM request_telemetry
                        WHERE request_id = :request_id
                        ORDER BY timestamp DESC
                        LIMIT 1
                    """),
                    {"request_id": request_id},
                )
                row = result.mappings().first()

            if row:
                break

            time.sleep(0.3)

        engine.dispose()

        label = f"Telemetry record ({expected_cache_status})"

        if not row:
            failed(label, f"No database row found for request {request_id}")
            return

        passed(label, f"Request {request_id} found in PostgreSQL")

        if row["status_code"] == 200 and row["success"] is True:
            passed(f"{label}: success status")
        else:
            failed(
                f"{label}: success status",
                f"status_code={row['status_code']}, success={row['success']}",
            )

        actual_cache = (row["cache_status"] or "").upper()

        if actual_cache == expected_cache_status:
            passed(f"{label}: cache status", actual_cache)
        else:
            failed(
                f"{label}: cache status",
                f"Expected {expected_cache_status}, got {actual_cache}",
            )

        if row["model"]:
            passed(f"{label}: model recorded", str(row["model"]))
        else:
            failed(f"{label}: model recorded", "Model is empty")

        if expected_cache_status == "MISS":
            if row["provider"]:
                passed(f"{label}: provider recorded", str(row["provider"]))
            else:
                failed(f"{label}: provider recorded", "Provider is empty")

        token_fields = [
            row["prompt_tokens"],
            row["completion_tokens"],
            row["total_tokens"],
        ]

        if all(value is not None and value >= 0 for value in token_fields):
            if row["total_tokens"] == (
                row["prompt_tokens"] + row["completion_tokens"]
            ):
                passed(
                    f"{label}: token accounting",
                    f"Prompt={row['prompt_tokens']}, "
                    f"Completion={row['completion_tokens']}, "
                    f"Total={row['total_tokens']}",
                )
            else:
                failed(
                    f"{label}: token accounting",
                    "Total tokens do not equal prompt + completion",
                )
        else:
            failed(
                f"{label}: token accounting",
                f"Invalid token values: {token_fields}",
            )

        cost = row["estimated_cost_usd"]

        if cost is None or cost < 0:
            failed(f"{label}: estimated cost", f"Invalid cost: {cost}")
        elif expected_cache_status == "HIT" and cost != 0:
            failed(
                f"{label}: estimated cost",
                f"Cache HIT should cost zero; recorded {cost}",
            )
        else:
            passed(f"{label}: estimated cost", str(cost))

        if expected_cache_status == "HIT":
            if (
                row["prompt_tokens"] == 0
                and row["completion_tokens"] == 0
                and row["total_tokens"] == 0
            ):
                passed("Cache HIT provider-token accounting", "All token counts are zero")
            else:
                failed(
                    "Cache HIT provider-token accounting",
                    "Cache HIT should record zero provider tokens",
                )

    except Exception as exc:
        failed(
            f"Telemetry record ({expected_cache_status})",
            str(exc),
        )


def check_real_llm_and_cache(offline=False):
    print("\n=== REAL LLM AND CACHE ===")

    if offline:
        skipped("Real provider completion", "Offline mode")
        skipped("Cache HIT/MISS through chat", "Offline mode")
        return

    if not API_KEY:
        skipped("Real provider completion", "Gateway API key not configured")
        skipped("Cache HIT/MISS through chat", "Gateway API key not configured")
        return

    # Same payload is sent twice to test caching.
    # Unique prompt avoids accidentally using an old cached result.
    unique_id = uuid.uuid4().hex[:10]

    payload = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Verification {unique_id}: "
                    "Reply with exactly GATEWAY_OK"
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": 32,
    }

    headers = {"X-API-Key": API_KEY}

    try:
        first = request(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json=payload,
        )

        if first.status_code != 200:
            failed(
                "Real provider completion",
                f"HTTP {first.status_code}: {first.text[:250]}",
            )
            skipped("Cache HIT/MISS through chat", "First provider request failed")
            return

        try:
            first_data = first.json()
        except Exception:
            failed("Real provider completion", "Response was not valid JSON")
            return

        if not isinstance(first_data, dict) or not first_data.get("choices"):
            failed("Real provider completion", "Missing choices in response")
            return

        passed("Real provider completion", "HTTP 200; completion returned")

        request_id = first.headers.get("x-request-id")
        cache_first = first.headers.get("x-cache", "not reported")

        passed(
            "First request metadata",
            f"Request ID: {'present' if request_id else 'not reported'}; "
            f"cache: {cache_first}",
        )

        check_telemetry_record(request_id, "MISS")

        second = request(
            "POST",
            "/v1/chat/completions",
            headers=headers,
            json=payload,
        )

        if second.status_code != 200:
            failed(
                "Repeated chat request",
                f"HTTP {second.status_code}: {second.text[:200]}",
            )
            return

        cache_second = second.headers.get("x-cache", "not reported")

        if cache_second.upper() == "HIT":
            passed("Repeated request served from cache", "X-Cache: HIT")
        else:
            failed(
                "Repeated request served from cache",
                f"Expected HIT; received {cache_second}",
            )
        second_request_id = second.headers.get("x-request-id")
        check_telemetry_record(second_request_id, "HIT")
        # Confirm response contains a completion.
        second_data = second.json()
        if second_data.get("choices"):
            passed("Cached response content")
        else:
            failed("Cached response content", "No choices in cached response")

    except Exception as exc:
        failed("Real provider/cache verification", str(exc))


# ---------------------------------------------------------
# Existing automated test suite
# ---------------------------------------------------------

def check_pytest(skip=False):
    print("\n=== AUTOMATED TEST SUITE ===")

    if skip:
        skipped("Pytest suite", "Skipped by command-line option")
        return

    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=ROOT,
            timeout=600,
            text=True,
        )

        if result.returncode == 0:
            passed("Pytest suite", "All tests passed")
        else:
            failed("Pytest suite", f"Exit code: {result.returncode}")

    except subprocess.TimeoutExpired:
        failed("Pytest suite", "Timed out after 600 seconds")
    except Exception as exc:
        failed("Pytest suite", str(exc))


# ---------------------------------------------------------
# Final report
# ---------------------------------------------------------

def final_report():
    print("\n" + "=" * 58)
    print("LLM GATEWAY - RELEASE VERIFICATION REPORT")
    print("=" * 58)

    counts = {
        status: sum(1 for _, result, _ in results if result == status)
        for status in ("PASS", "FAIL", "SKIP")
    }

    print(f"PASS : {counts['PASS']}")
    print(f"FAIL : {counts['FAIL']}")
    print(f"SKIP : {counts['SKIP']}")
    print("-" * 58)

    if counts["FAIL"]:
        print("RESULT: VERIFICATION FAILED")
    elif counts["SKIP"]:
        print("RESULT: PARTIAL VERIFICATION - SKIPPED CHECKS REMAIN")
    else:
        print("RESULT: ALL VERIFICATION CHECKS PASSED")

    print("=" * 58)

    if counts["FAIL"]:
        print("\nFailed checks:")
        for name, status, detail in results:
            if status == "FAIL":
                print(f"- {name}: {detail}")

    if counts["SKIP"]:
        print("\nSkipped checks:")
        for name, status, detail in results:
            if status == "SKIP":
                print(f"- {name}: {detail}")

    return counts


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="LLM Gateway release verification"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip real external LLM provider calls",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip the automated pytest suite",
    )
    args = parser.parse_args()

    print("=" * 58)
    print("LLM GATEWAY - RELEASE VERIFICATION")
    print("=" * 58)
    print(f"Gateway: {BASE_URL}")
    print(f"Mode: {'OFFLINE' if args.offline else 'FULL'}")

    if not check_application(args.offline):
        print("\nGateway is unreachable. Stopping verification.")
        final_report()
        sys.exit(1)

    check_redis()
    check_database()
    check_authentication()
    check_analytics()
    check_chat_validation()
    check_live_model_routing(args.offline)
    check_explicit_model_selection(args.offline)
    check_real_llm_and_cache(args.offline)
    check_pytest(args.skip_pytest)

    counts = final_report()
    client.close()

    if counts["FAIL"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
