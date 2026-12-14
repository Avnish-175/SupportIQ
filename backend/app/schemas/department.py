import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class DepartmentCreateRequest(BaseModel):
    """Request schema for creating a department."""

    name: str = Field(..., min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=1000)


class DepartmentUpdateRequest(BaseModel):
    """Request schema for updating a department."""

    name: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    is_active: bool | None = None


class DepartmentResponse(BaseModel):
    """Department response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    organization_id: uuid.UUID
    name: str
    description: str | None
    is_active: bool
    created_at: datetime
    updated_at: datetime
