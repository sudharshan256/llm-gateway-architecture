
# Resilient & Cost-Optimized LLM Gateway

A centralized FastAPI gateway for multiple Large Language Model providers.

The gateway provides:

- OpenAI-compatible chat completion endpoint
- Multiple LLM provider integration through LiteLLM
- Automatic task category and complexity classification
- Complexity-based model routing
- Explicit model selection
- Provider failover
- Redis response caching
- Redis sliding-window rate limiting
- API-key authentication
- Dashboard authentication
- PostgreSQL request telemetry
- Cost estimation
- Analytics API
- Chart.js monitoring dashboard
- Dataset validation and ML evaluation tools

## Architecture

```text
Client
  |
  v
FastAPI Gateway
  |
  +--> API Key Authentication
  |
  +--> Redis Rate Limiter
  |
  +--> Prompt Analysis
  |      |
  |      +--> Task Category Classifier
  |      |
  |      +--> Complexity Classifier
  |
  +--> Model Router
  |
  +--> Redis Cache
  |      |
  |      +--> Cache Hit --> Return Response
  |      |
  |      +--> Cache Miss / Bypass
  |                |
  |                v
  |          LiteLLM Provider Layer
  |                |
  |                +--> Gemini
  |                +--> Groq
  |                +--> Cloudflare
  |
  +--> PostgreSQL Telemetry
  |
  +--> Analytics API
          |
          +--> Monitoring Dashboard
```

## Technology Stack

| Component | Technology |
|---|---|
| API framework | FastAPI |
| LLM abstraction | LiteLLM |
| ML classification | Scikit-learn |
| Text features | TF-IDF |
| Cache | Redis |
| Rate limiting | Redis Lua |
| Database | PostgreSQL |
| ORM | SQLAlchemy |
| Migrations | Alembic |
| Dashboard | HTML, CSS, JavaScript |
| Charts | Chart.js |
| Testing | Pytest |

## Supported Providers

| Provider | Configured model |
|---|---|
| Gemini | gemini/gemini-2.5-flash |
| Groq | groq/openai/gpt-oss-120b |
| Cloudflare | cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast |



## Dashboard Preview

![LLM Gateway Dashboard](docs/dashboard.png)


Provider availability depends on valid credentials, account access, model availability, and provider-side limits.

## Requirements

- Python 3.11 or newer
- Redis
- PostgreSQL
- Provider API credentials
- Windows, Linux, or macOS

The application can start without PostgreSQL configured, but database-backed telemetry and analytics require it. Redis is required for rate limiting and caching.

## Installation

Clone or copy the project and open its root directory.

Create a virtual environment:

```cmd
python -m venv venv
```

Activate it:

```cmd
venv\Scripts\activate
```

Install dependencies:

```cmd
pip install -r requirements.txt
```

Create `.env` using `.env.example` as a reference.

Never commit or share `.env`.


## Redis

Redis is required for caching and rate limiting.

Docker is the easiest way to run Redis locally.

Create and start a Redis container:

```cmd
docker run -d --name llm-gateway-redis -p 6379:6379 --restart unless-stopped redis:7-alpine
```

If the container already exists but is stopped:

```cmd
docker start llm-gateway-redis
```

Verify the connection:

```cmd
docker exec -it llm-gateway-redis redis-cli ping
```

Expected response:

```text
PONG
```

Configure `REDIS_URL` in `.env`:

```env
REDIS_URL=redis://localhost:6379/0
```



## Database Setup

PostgreSQL is optional for basic application startup.

It is required for persistent telemetry and analytics.

To enable database functionality:

1. Install and start PostgreSQL.
2. Create a database named `llm_gateway`.
3. Configure `DATABASE_URL` in `.env`.

Example:

```env
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/llm_gateway
```

Apply database migrations:

```cmd
alembic upgrade head
```

If you do not want database functionality, leave `DATABASE_URL` unset.

Do not use `Base.metadata.create_all()` as a production schema migration strategy.


## Run the Application

```cmd
uvicorn app.main:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

Dashboard:

http://127.0.0.1:8000/dashboard

Liveness:

http://127.0.0.1:8000/health/live

Readiness:

http://127.0.0.1:8000/health/ready

## Chat Completion API

Endpoint:

```text
POST /v1/chat/completions
```

Required header:

```text
X-API-Key: YOUR_GATEWAY_API_KEY
```

Example request:

```json
{
  "model": "auto",
  "messages": [
    {
      "role": "user",
      "content": "Explain how a Python dictionary works."
    }
  ],
  "temperature": 0.7,
  "max_tokens": 500
}
```

Supported model values:

- `auto`
- `gemini/gemini-2.5-flash`
- `groq/openai/gpt-oss-120b`
- `cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast`

## Model Routing

The gateway analyzes the user prompt using two classifiers:

1. Task category classifier
2. Complexity classifier

The router considers the predicted complexity and confidence.

Explicit model selection takes priority over automatic routing.

Low-confidence predictions use the configured conservative routing policy.

## Cache

Redis caches eligible successful responses.

Cache keys are based on normalized request data, including:

- Selected model
- Messages
- Temperature
- Maximum output tokens
- Cache version
- Routing version

Cache statuses:

| Status | Meaning |
|---|---|
| HIT | Response served from Redis |
| MISS | No cached response; provider path used |
| BYPASS | Provider path used, but response was not cached |

Cache is an optimization. Cache failures should not prevent a successful provider response.

## Rate Limiting

The gateway uses a Redis sliding-window rate limiter.

Current configured policy:

- 10 requests
- 60-second window
- Rate limit keyed using a hash of the API key

Rate limiting fails closed if Redis is unavailable.

## Provider Failover

The gateway attempts the selected provider first.

Eligible transient provider errors can trigger fallback to another configured provider.

Permanent authentication or request errors should not trigger unnecessary fallback attempts.

Provider calls have a configured timeout.

## Telemetry

The gateway records request information such as:

- Request ID
- Timestamp
- Task category
- Task complexity
- Provider and model
- Cache status
- Fallback information
- Latency
- Token usage
- Estimated cost
- HTTP status
- Success or failure

Unknown model pricing is represented as unknown rather than incorrectly reported as free.

Cache-served requests do not count as new provider token usage.

## Analytics

Available endpoints:

| Endpoint | Purpose |
|---|---|
| `/analytics/overview` | Request and usage summary |
| `/analytics/providers` | Provider-level statistics |
| `/analytics/cache` | Cache performance |
| `/analytics/costs` | Token usage and estimated costs |
| `/analytics/routing` | Complexity and fallback statistics |

Analytics endpoints and the dashboard require dashboard authentication.

## Machine Learning Dataset Tools

Dataset location:

```text
tests/dataset/llm_gateway_dataset_1794_candidate.jsonl
```

Audit dataset integrity:

```cmd
python app/ml/audit_dataset.py
```

Evaluate existing classifiers:

```cmd
python app/ml/evaluate_models.py
```

The evaluation script does not retrain or overwrite models.

Keep the testing split separate from model training and validation-based tuning.

## Tests

Run the complete test suite:

```cmd
pytest -q
```

Tests requiring live Redis, PostgreSQL, or provider credentials need those services configured.

## Security Notes

- Keep provider credentials in `.env`.
- Never expose the gateway API key in frontend JavaScript.
- Use separate dashboard credentials.
- Do not expose HTTP Basic authentication over plain HTTP on an untrusted network.
- Use HTTPS and a suitable reverse proxy before public deployment.
- Keep debug mode disabled outside development.
- Never log API keys or full authorization headers.

## Project Status

Version: 1.0 development

The project is intended as a learning and engineering demonstration of multi-provider LLM orchestration, caching, routing, failover, telemetry, and monitoring.
