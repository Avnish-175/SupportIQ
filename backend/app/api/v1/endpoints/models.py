import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    OrganizationContext,
    require_admin,
    require_platform_admin,
)
from app.db.session import get_db
from app.models.user import User
from app.schemas.model_version import ModelVersionRegisterRequest, ModelVersionResponse
from app.services import model_version_service

router = APIRouter(
    prefix="/organizations/{organization_id}/models",
    tags=["Model Management"],
)


@router.post(
    "",
    response_model=ModelVersionResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_model(
    payload: ModelVersionRegisterRequest,
    _context: OrganizationContext = Depends(require_admin),
    platform_admin: User = Depends(require_platform_admin),
    db: Session = Depends(get_db),
) -> ModelVersionResponse:
    """Register a new local model version (platform ADMIN only)."""
    mv = model_version_service.register_model_version(db, platform_admin, payload)
    return ModelVersionResponse.model_validate(mv)


@router.get("", response_model=list[ModelVersionResponse])
def list_models(
    _context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> list[ModelVersionResponse]:
    """List registered model versions (ADMIN only)."""
    return [
        ModelVersionResponse.model_validate(m)
        for m in model_version_service.list_model_versions(db)
    ]


@router.get("/{model_id}", response_model=ModelVersionResponse)
def get_model(
    model_id: uuid.UUID,
    _context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> ModelVersionResponse:
    """Get details for a registered model version (ADMIN only)."""
    return ModelVersionResponse.model_validate(
        model_version_service.get_model_version(db, model_id)
    )


@router.post("/{model_id}/activate", response_model=ModelVersionResponse)
def activate_model(
    model_id: uuid.UUID,
    context: OrganizationContext = Depends(require_admin),
    platform_admin: User = Depends(require_platform_admin),
    db: Session = Depends(get_db),
) -> ModelVersionResponse:
    """Activate a model version after validating local artifacts (platform ADMIN only)."""
    mv = model_version_service.activate_model_version(
        db, context.organization.id, platform_admin, model_id
    )
    return ModelVersionResponse.model_validate(mv)


@router.post("/{model_id}/deactivate", response_model=ModelVersionResponse)
def deactivate_model(
    model_id: uuid.UUID,
    context: OrganizationContext = Depends(require_admin),
    platform_admin: User = Depends(require_platform_admin),
    db: Session = Depends(get_db),
) -> ModelVersionResponse:
    """Deactivate a model version (platform ADMIN only)."""
    mv = model_version_service.deactivate_model_version(
        db, context.organization.id, platform_admin, model_id
    )
    return ModelVersionResponse.model_validate(mv)
