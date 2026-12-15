"""Phase 16: users.is_platform_admin and ai_predictions table

Revision ID: 0004_phase16_platform_admin_and_ai_predictions
Revises: 0003_phase11_model_versions
Create Date: 2026-12-16

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0004_phase16_platform_admin_and_ai_predictions"
down_revision: Union[str, Sequence[str], None] = "0003_phase11_model_versions"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column(
            "is_platform_admin",
            sa.Boolean(),
            nullable=False,
            server_default=sa.text("false"),
        ),
    )

    op.create_table(
        "ai_predictions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("organization_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("ticket_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("predicted_intent", sa.String(length=255), nullable=False),
        sa.Column("suggested_department", sa.String(length=120), nullable=True),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("predicted_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["model_version_id"], ["model_versions.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(
            ["organization_id"], ["organizations.id"], ondelete="RESTRICT"
        ),
        sa.ForeignKeyConstraint(["ticket_id"], ["tickets.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_ai_predictions_organization_id",
        "ai_predictions",
        ["organization_id"],
        unique=False,
    )
    op.create_index(
        "ix_ai_predictions_ticket_id", "ai_predictions", ["ticket_id"], unique=False
    )
    op.create_index(
        "ix_ai_predictions_model_version_id",
        "ai_predictions",
        ["model_version_id"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("ix_ai_predictions_model_version_id", table_name="ai_predictions")
    op.drop_index("ix_ai_predictions_ticket_id", table_name="ai_predictions")
    op.drop_index("ix_ai_predictions_organization_id", table_name="ai_predictions")
    op.drop_table("ai_predictions")
    op.drop_column("users", "is_platform_admin")
