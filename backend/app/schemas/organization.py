import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.membership import MembershipRole


class OrganizationCreateRequest(BaseModel):
    """Request schema for creating an organization."""

    name: str = Field(..., min_length=2, max_length=255)
    slug: str | None = Field(default=None, min_length=2, max_length=120)
    description: str | None = Field(default=None, max_length=2000)


class OrganizationUpdateRequest(BaseModel):
    """Request schema for updating an organization."""

    name: str | None = Field(default=None, min_length=2, max_length=255)
    description: str | None = Field(default=None, max_length=2000)
    is_active: bool | None = None


class OrganizationResponse(BaseModel):
    """Organization response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    slug: str
    description: str | None
    is_active: bool
    created_at: datetime
    updated_at: datetime


class OrganizationWithRoleResponse(OrganizationResponse):
    """Organization response including the current user's role."""

    role: MembershipRole
