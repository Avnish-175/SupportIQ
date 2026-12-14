import uuid
from datetime import datetime

from pydantic import BaseModel


class AITriageCandidate(BaseModel):
    """Candidate intent label and confidence score."""

    label: str
    confidence: float


class AITriageResponse(BaseModel):
    """Advisory AI triage prediction response (never mutates ticket state)."""

    ticket_id: uuid.UUID
    predicted_intent: str
    confidence: float
    top_k: list[AITriageCandidate]
    suggested_department: str | None
    model_name: str
    model_version: str
    predicted_at: datetime
