
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.core.config import settings
from app.core.database import engine
from app.core.redis import check_redis_connection, close_redis_connection
from app.core.security import verify_dashboard_access
from app.routes.analytics import router as analytics_router
from app.routes.chat import router as chat_router

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s", settings.APP_NAME)

    try:
        redis_ready = await check_redis_connection()
        if redis_ready:
            logger.info("Redis connection established.")
        else:
            logger.warning("Redis is unavailable at startup.")
    except Exception:
        logger.exception("Redis startup check failed.")

    yield

    try:
        await close_redis_connection()
        logger.info("Redis connection closed.")
    except Exception:
        logger.exception("Redis shutdown cleanup failed.")

    if engine is not None:
        engine.dispose()
        logger.info("Database connection pool disposed.")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="A centralized gateway for multiple LLM providers.",
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


@app.get("/", tags=["Health"])
async def root():
    return {
        "message": "LLM Gateway is running.",
        "status": "alive",
    }


@app.get("/health/live", tags=["Health"])
async def liveness():
    return {"status": "alive"}


@app.get("/health/ready", tags=["Health"])
async def readiness():
    redis_ready = False
    database_ready = False

    try:
        redis_ready = bool(await check_redis_connection())
    except Exception:
        logger.exception("Redis readiness check failed.")

    if engine is not None:
        try:
            with engine.connect() as connection:
                connection.execute(text("SELECT 1"))
            database_ready = True
        except Exception:
            logger.exception("Database readiness check failed.")

    if not redis_ready or not database_ready:
        raise HTTPException(
            status_code=503,
            detail={
                "status": "not_ready",
                "redis": redis_ready,
                "database": database_ready,
            },
        )

    return {
        "status": "ready",
        "redis": True,
        "database": True,
    }


@app.get("/dashboard", include_in_schema=False)
async def dashboard(
    username: str = Depends(verify_dashboard_access),
):
    return FileResponse(STATIC_DIR / "index.html")


app.include_router(chat_router)
app.include_router(analytics_router)
