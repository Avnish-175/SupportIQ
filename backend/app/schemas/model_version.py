import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.model_version import ModelArchitecture


class ModelVersionRegisterRequest(BaseModel):
    """Request schema for registering a local model version (ADMIN only)."""

    model_name: str = Field(..., min_length=2, max_length=120)
    architecture: ModelArchitecture
    version: str = Field(..., min_length=1, max_length=64)
    artifact_subpath: str = Field(..., min_length=1, max_length=255)
    label_field: str = Field(default="intent_label", min_length=2, max_length=64)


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
