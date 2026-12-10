
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Resilient & Cost-Optimized LLM Gateway"
    APP_VERSION: str = "1.0.0"

    DEBUG: bool = False

    CACHE_TTL: int = 3600
    REDIS_URL: str = "redis://localhost:6379/0"

    DATABASE_URL: str | None = None

    OPENAI_API_KEY: str | None = None
    GEMINI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    GROQ_API_KEY: str | None = None

    CLOUDFLARE_ACCOUNT_ID: str | None = None
    CLOUDFLARE_API_TOKEN: str | None = None

    GATEWAY_API_KEY: str | None = None

    DASHBOARD_USERNAME: str | None = None
    DASHBOARD_PASSWORD: str | None = None

    PROVIDER_TIMEOUT_SECONDS: int = Field(default=45, ge=1, le=300)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


settings = Settings()
