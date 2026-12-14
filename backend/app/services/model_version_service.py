import uuid
from pathlib import Path

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AppException
from app.models.model_version import ModelVersion
from app.models.user import User
from app.schemas.model_version import ModelVersionRegisterRequest
from app.services.audit_service import record_audit_log
from ml.inference import (
    ModelUnavailableError,
    ModelVersionInfo,
    get_prediction_service,
    validate_artifacts_exist,
)


def _resolve_safe_artifact_dir(artifact_subpath: str) -> str:
    """Resolve artifact_subpath strictly inside MODEL_ARTIFACTS_BASE_DIR."""
    base_dir = Path(get_settings().MODEL_ARTIFACTS_BASE_DIR).resolve()
    candidate = (base_dir / artifact_subpath).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        raise AppException(
            message="Artifact location must reside within the configured model directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_artifact_location",
        )
    return str(candidate)


def _to_version_info(mv: ModelVersion) -> ModelVersionInfo:
    return ModelVersionInfo(
        model_name=mv.model_name,
        architecture=mv.architecture.value,
        version=mv.version,
        artifact_dir=mv.artifact_dir,
        label_field=mv.label_field,
        is_active=mv.is_active,
        created_at=mv.created_at,
    )


def register_model_version(
    db: Session, actor: User, payload: ModelVersionRegisterRequest
) -> ModelVersion:
    """Register a new model version without overwriting existing versions."""
    existing = db.scalar(
        select(ModelVersion).where(
            ModelVersion.model_name == payload.model_name.strip(),
            ModelVersion.version == payload.version.strip(),
        )
    )
    if existing is not None:
        raise AppException(
            message="This model name and version is already registered.",
            status_code=status.HTTP_409_CONFLICT,
            code="model_version_exists",
        )

    safe_dir = _resolve_safe_artifact_dir(payload.artifact_subpath.strip())
    mv = ModelVersion(
        model_name=payload.model_name.strip(),
        architecture=payload.architecture,
        version=payload.version.strip(),
        artifact_dir=safe_dir,
        label_field=payload.label_field.strip(),
        is_active=False,
        created_by=actor.id,
    )
    db.add(mv)
    db.commit()
    db.refresh(mv)
    return mv


def list_model_versions(db: Session) -> list[ModelVersion]:
    """List all registered model versions."""
    return list(
        db.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()
    )


def get_model_version(db: Session, model_id: uuid.UUID) -> ModelVersion:
    """Retrieve a registered model version by ID."""
    mv = db.scalar(select(ModelVersion).where(ModelVersion.id == model_id))
    if mv is None:
        raise AppException(
            message="Model version not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="model_version_not_found",
        )
    return mv


def activate_model_version(
    db: Session, organization_id: uuid.UUID, actor: User, model_id: uuid.UUID
) -> ModelVersion:
    """Validate artifacts and activate a model version, deactivating prior active ones."""
    mv = get_model_version(db, model_id)
    try:
        validate_artifacts_exist(_to_version_info(mv))
    except ModelUnavailableError:
        raise AppException(
            message="Cannot activate model version: required local artifacts are missing or invalid.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="model_artifacts_unavailable",
        )

    previous_active = list(
        db.scalars(
            select(ModelVersion).where(
                ModelVersion.label_field == mv.label_field,
                ModelVersion.is_active.is_(True),
                ModelVersion.id != mv.id,
            )
        ).all()
    )
    for prev in previous_active:
        prev.is_active = False
        db.add(prev)

    mv.is_active = True
    db.add(mv)
    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=actor.id,
        action="MODEL_ACTIVATED",
        new_value={
            "model_id": str(mv.id),
            "model_name": mv.model_name,
            "version": mv.version,
            "label_field": mv.label_field,
        },
    )
    db.commit()
    db.refresh(mv)
    get_prediction_service().invalidate_cache(label_field=mv.label_field)
    return mv


def deactivate_model_version(
    db: Session, organization_id: uuid.UUID, actor: User, model_id: uuid.UUID
) -> ModelVersion:
    """Deactivate a model version and invalidate the inference cache."""
    mv = get_model_version(db, model_id)
    mv.is_active = False
    db.add(mv)
    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=actor.id,
        action="MODEL_DEACTIVATED",
        new_value={
            "model_id": str(mv.id),
            "model_name": mv.model_name,
            "version": mv.version,
            "label_field": mv.label_field,
        },
    )
    db.commit()
    db.refresh(mv)
    get_prediction_service().invalidate_cache(label_field=mv.label_field)
    return mv
