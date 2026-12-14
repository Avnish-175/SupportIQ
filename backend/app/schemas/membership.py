import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.core.security import BCRYPT_MAX_PASSWORD_BYTES
from app.models.membership import MembershipRole


class AgentAddRequest(BaseModel):
    """Request schema for an ADMIN to add an existing user as an AGENT."""

    email: EmailStr


class CustomerRegisterRequest(BaseModel):
    """Request schema for public customer registration against an organization slug."""

    full_name: str = Field(..., min_length=2, max_length=255)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)

    @field_validator("full_name")
    @classmethod
    def normalize_full_name(cls, value: str) -> str:
        normalized = value.strip()
        if len(normalized) < 2:
            raise ValueError("Full name must contain at least two non-whitespace characters.")
        return normalized

    @field_validator("password")
    @classmethod
    def validate_password_bytes(cls, value: str) -> str:
        if len(value.encode("utf-8")) > BCRYPT_MAX_PASSWORD_BYTES:
            raise ValueError("Password must not exceed 72 UTF-8 bytes.")
        return value


class MembershipResponse(BaseModel):
    """Membership response schema."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    user_id: uuid.UUID
    organization_id: uuid.UUID
    role: MembershipRole
    is_active: bool
    joined_at: datetime


class OrganizationMemberResponse(BaseModel):
    """Member details within an organization (never exposes password hashes)."""

    membership_id: uuid.UUID
    user_id: uuid.UUID
    full_name: str
    email: EmailStr
    role: MembershipRole
    is_active: bool
    joined_at: datetime
