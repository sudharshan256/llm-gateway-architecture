
from alembic import op
import sqlalchemy as sa


revision = "0001_initial_telemetry"
down_revision = None
branch_labels = None
depends_on = None



def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if inspector.has_table("request_telemetry"):
        existing_columns = {
            column["name"]
            for column in inspector.get_columns("request_telemetry")
        }

        required_columns = {
            "id",
            "request_id",
            "timestamp",
            "task_category",
            "task_complexity",
            "provider",
            "model",
            "fallback_used",
            "fallback_reason",
            "cache_status",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "estimated_cost_usd",
            "status_code",
            "success",
        }

        missing_columns = required_columns - existing_columns

        if missing_columns:
            raise RuntimeError(
                "Existing telemetry table is missing columns: "
                f"{sorted(missing_columns)}"
            )

        return

    op.create_table(
        "request_telemetry",
        sa.Column("id", sa.Integer(), primary_key=True, nullable=False),
        sa.Column("request_id", sa.String(length=36), nullable=False),
        sa.Column(
            "timestamp",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column("task_category", sa.String(length=100), nullable=True),
        sa.Column("task_complexity", sa.String(length=50), nullable=True),
        sa.Column("provider", sa.String(length=50), nullable=True),
        sa.Column("model", sa.String(length=150), nullable=True),
        sa.Column(
            "fallback_used",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("fallback_reason", sa.Text(), nullable=True),
        sa.Column("cache_status", sa.String(length=20), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("estimated_cost_usd", sa.Float(), nullable=True),
        sa.Column("status_code", sa.Integer(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=False),
    )

    op.create_index(
        "ix_request_telemetry_id",
        "request_telemetry",
        ["id"],
    )
    op.create_index(
        "ix_request_telemetry_request_id",
        "request_telemetry",
        ["request_id"],
        unique=True,
    )
    op.create_index(
        "ix_request_telemetry_timestamp",
        "request_telemetry",
        ["timestamp"],
    )


def downgrade():
    # This baseline migration is intentionally non-destructive.
    # Existing telemetry data must never be dropped by a rollback.
    pass
