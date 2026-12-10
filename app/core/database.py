
import logging

from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.core.config import settings

logger = logging.getLogger(__name__)

Base = declarative_base()

engine = None
SessionLocal = None

if settings.DATABASE_URL:
    engine = create_engine(
        settings.DATABASE_URL,
        pool_pre_ping=True,
        pool_recycle=1800,
    )

    SessionLocal = sessionmaker(
        autocommit=False,
        autoflush=False,
        bind=engine,
    )
else:
    logger.warning(
        "DATABASE_URL is not configured. Database-backed features "
        "will be unavailable."
    )


def get_db():
    if SessionLocal is None:
        raise HTTPException(
            status_code=503,
            detail="Database service is not configured.",
        )

    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()
