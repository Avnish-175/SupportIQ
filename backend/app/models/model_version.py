import enum
import uuid
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Enum, ForeignKey, Index, String, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class ModelArchitecture(str, enum.Enum):
    """Supported SupportIQ ML model architectures."""

    BASELINE = "baseline"
    CUSTOM_TRANSFORMER = "custom_transformer"
    DISTILBERT = "distilbert"
    DISTILBERT_LORA = "distilbert_lora"


class ModelVersion(Base):
    """Persistent registry of trained ML model versions."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_name", "version", name="uq_model_name_version"),
        Index("ix_model_versions_label_field_active", "label_field", "is_active"),
        Index(
            "uq_model_versions_one_active_per_task",
            "label_field",
            unique=True,
            postgresql_where=text("is_active IS TRUE"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    architecture: Mapped[ModelArchitecture] = mapped_column(
        Enum(ModelArchitecture, name="model_architecture", native_enum=True),
        nullable=False,
    )
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_dir: Mapped[str] = mapped_column(String(512), nullable=False)
    label_field: Mapped[str] = mapped_column(
        String(64), default="intent_label", nullable=False
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
    created_by: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="RESTRICT"),
        nullable=False,
    )

    creator: Mapped["User"] = relationship("User")
