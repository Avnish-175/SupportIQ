import uuid
from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, ForeignKey, Index, String
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


class AIPrediction(Base):
    """Structured advisory AI intent prediction record for a support ticket."""

    __tablename__ = "ai_predictions"
    __table_args__ = (
        Index("ix_ai_predictions_organization_id", "organization_id"),
        Index("ix_ai_predictions_ticket_id", "ticket_id"),
        Index("ix_ai_predictions_model_version_id", "model_version_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    organization_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("organizations.id", ondelete="RESTRICT"),
        nullable=False,
    )
    ticket_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("tickets.id", ondelete="RESTRICT"),
        nullable=False,
    )
    model_version_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("model_versions.id", ondelete="RESTRICT"),
        nullable=False,
    )
    predicted_intent: Mapped[str] = mapped_column(String(255), nullable=False)
    suggested_department: Mapped[str | None] = mapped_column(String(120), nullable=True)
    confidence_score: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    ticket: Mapped["Ticket"] = relationship("Ticket")
    model_version: Mapped["ModelVersion"] = relationship("ModelVersion")
