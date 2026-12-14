"""Phase 11: model_versions table

Revision ID: 0003_phase11_model_versions
Revises: 0002_phase3_tickets
Create Date: 2026-12-15
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = "0003_phase11_model_versions"
down_revision: Union[str, Sequence[str], None] = "0002_phase3_tickets"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    arch_enum = postgresql.ENUM(
        "baseline",
        "custom_transformer",
        "distilbert",
        "distilbert_lora",
        name="model_architecture",
        create_type=False,
    )
    arch_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "model_versions",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("model_name", sa.String(length=120), nullable=False),
        sa.Column("architecture", arch_enum, nullable=False),
        sa.Column("version", sa.String(length=64), nullable=False),
        sa.Column("artifact_dir", sa.String(length=512), nullable=False),
        sa.Column("label_field", sa.String(length=64), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        sa.ForeignKeyConstraint(["created_by"], ["users.id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("model_name", "version", name="uq_model_name_version"),
    )
    op.create_index(
        "ix_model_versions_label_field_active",
        "model_versions",
        ["label_field", "is_active"],
        unique=False,
    )
    op.create_index(
        "uq_model_versions_one_active_per_task",
        "model_versions",
        ["label_field"],
        unique=True,
        postgresql_where=sa.text("is_active IS TRUE"),
    )


def downgrade() -> None:
    op.drop_index(
        "uq_model_versions_one_active_per_task", table_name="model_versions"
    )
    op.drop_index("ix_model_versions_label_field_active", table_name="model_versions")
    op.drop_table("model_versions")
    postgresql.ENUM(name="model_architecture").drop(op.get_bind(), checkfirst=True)
