import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.model_version import ModelArchitecture


class ModelVersionRegisterRequest(BaseModel):
    """Request schema for registering a local model version (ADMIN only)."""

    model_name: str = Field(..., min_length=2, max_length=120)
    architecture: ModelArchitecture
    version: str = Field(..., min_length=1, max_length=64)
    artifact_subpath: str = Field(..., min_length=1, max_length=255)
    label_field: str = Field(default="intent_label", min_length=2, max_length=64)

    @field_validator("model_name", "version", "artifact_subpath", "label_field")
    @classmethod
    def strip_required_values(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value


class ModelVersionResponse(BaseModel):
    """Public model version response (never exposes local filesystem paths)."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    model_name: str
    architecture: ModelArchitecture
    version: str
    label_field: str
    is_active: bool
    created_at: datetime
    created_by: uuid.UUID
