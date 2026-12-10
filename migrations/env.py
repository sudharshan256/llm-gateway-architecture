
from alembic import context
from sqlalchemy import pool

from app.core.config import settings
from app.core.database import Base, engine
from app.models.telemetry import RequestTelemetry

config = context.config
target_metadata = Base.metadata


def run_migrations_offline():
    if not settings.DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured.")

    context.configure(
        url=settings.DATABASE_URL,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    if engine is None:
        raise RuntimeError("DATABASE_URL is not configured.")

    with engine.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
