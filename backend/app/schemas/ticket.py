import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.ticket import TicketPriority, TicketStatus
from app.models.ticket_message import MessageType


class TicketCreateRequest(BaseModel):
    """Request schema for creating a support ticket."""

    subject: str = Field(..., min_length=3, max_length=255)
    description: str = Field(..., min_length=5, max_length=10000)
    category: str = Field(default="General", min_length=2, max_length=100)
    department_id: uuid.UUID | None = None

    @field_validator("subject", "description", "category")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field cannot be empty or whitespace-only.")
        return stripped


class TicketUpdateRequest(BaseModel):
    """Request schema for updating ticket fields (AGENT/ADMIN only)."""

    status: TicketStatus | None = None
    priority: TicketPriority | None = None
    department_id: uuid.UUID | None = None
    category: str | None = Field(default=None, min_length=2, max_length=100)

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("Category cannot be empty or whitespace-only.")
        return stripped


class TicketAssignRequest(BaseModel):
    """Request schema for assigning or reassigning a ticket to an agent."""

    agent_id: uuid.UUID
    reason: str | None = Field(default=None, max_length=1000)


class TicketMessageCreateRequest(BaseModel):
    """Request schema for posting a reply or internal note on a ticket."""

    body: str = Field(..., min_length=1, max_length=10000)
    message_type: MessageType | None = None

    @field_validator("body")
    @classmethod
    def validate_body(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Message body cannot be empty or whitespace-only.")
        return stripped


class TicketMessageResponse(BaseModel):
    """Ticket message response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ticket_id: uuid.UUID
    sender_id: uuid.UUID
    sender_name: str | None = None
    body: str
    message_type: MessageType
    created_at: datetime
    updated_at: datetime


class TicketResponse(BaseModel):
    """Ticket response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    ticket_number: int
    subject: str
    description: str
    status: TicketStatus
    priority: TicketPriority
    category: str
    customer_id: uuid.UUID
    assigned_agent_id: uuid.UUID | None
    department_id: uuid.UUID | None
    created_at: datetime
    updated_at: datetime
    resolved_at: datetime | None
    closed_at: datetime | None


class AuditLogResponse(BaseModel):
    """Ticket audit log entry response."""

    id: uuid.UUID
    action: str
    actor_id: uuid.UUID
    actor_name: str | None = None
    previous_value: dict | None = None
    new_value: dict | None = None
    created_at: datetime


class TicketSummaryResponse(BaseModel):
    """Organization-scoped ticket analytics summary."""

    total: int
    open: int
    in_progress: int
    waiting_for_customer: int
    resolved: int
    closed: int
    unassigned: int
    by_status: list[dict[str, str | int]]
    by_priority: list[dict[str, str | int]]
    by_department: list[dict[str, str | int]]
    daily_trend: list[dict[str, str | int]]
