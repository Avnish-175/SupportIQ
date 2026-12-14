import uuid
from pathlib import Path

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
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
    """Resolve a non-root artifact subdirectory strictly inside the configured root."""
    if not artifact_subpath or not artifact_subpath.strip():
        raise AppException(
            message="An artifact subdirectory is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_artifact_location",
        )
    base_dir = Path(get_settings().MODEL_ARTIFACTS_BASE_DIR).resolve()
    candidate = (base_dir / artifact_subpath.strip()).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        candidate = None
    if candidate is None or candidate == base_dir:
        raise AppException(
            message="Artifact location must be a child of the configured model directory.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_artifact_location",
        )
    return str(candidate)


def _resolve_registered_artifact_dir(artifact_dir: str) -> str:
    """Revalidate persisted paths at activation and inference time."""
    base_dir = Path(get_settings().MODEL_ARTIFACTS_BASE_DIR).resolve()
    candidate = Path(artifact_dir).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError:
        raise ModelUnavailableError(
            "Registered model artifact path is outside the configured model directory."
        )
    if candidate == base_dir or not candidate.is_dir():
        raise ModelUnavailableError("Registered model artifact directory is unavailable.")
    return str(candidate)


def to_model_version_info(mv: ModelVersion) -> ModelVersionInfo:
    """Convert a DB record after revalidating its server-controlled artifact path."""
    return ModelVersionInfo(
        model_name=mv.model_name,
        architecture=mv.architecture.value,
        version=mv.version,
        artifact_dir=_resolve_registered_artifact_dir(mv.artifact_dir),
        label_field=mv.label_field,
        is_active=mv.is_active,
        created_at=mv.created_at,
    )


def register_model_version(
    db: Session, actor: User, payload: ModelVersionRegisterRequest
) -> ModelVersion:
    """Register a new model version without overwriting existing versions."""
    model_name = payload.model_name.strip()
    version = payload.version.strip()
    label_field = payload.label_field.strip()
    existing = db.scalar(
        select(ModelVersion).where(
            ModelVersion.model_name == model_name,
            ModelVersion.version == version,
        )
    )
    if existing is not None:
        raise AppException(
            message="This model name and version is already registered.",
            status_code=status.HTTP_409_CONFLICT,
            code="model_version_exists",
        )

    safe_dir = _resolve_safe_artifact_dir(payload.artifact_subpath)
    mv = ModelVersion(
        model_name=model_name,
        architecture=payload.architecture,
        version=version,
        artifact_dir=safe_dir,
        label_field=label_field,
        is_active=False,
        created_by=actor.id,
    )
    db.add(mv)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise AppException(
            message="This model name and version is already registered.",
            status_code=status.HTTP_409_CONFLICT,
            code="model_version_exists",
        )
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
    """Validate artifacts and atomically switch the active version for a task."""
    mv = get_model_version(db, model_id)
    try:
        version_info = to_model_version_info(mv)
        validate_artifacts_exist(version_info)
    except ModelUnavailableError:
        raise AppException(
            message="Cannot activate model version: required local artifacts are missing, invalid, or outside the configured model directory.",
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
    for previous in previous_active:
        previous.is_active = False
        db.add(previous)

    # Flush deactivations before setting the new row active. The partial unique
    # index remains the final guard against concurrent activations.
    try:
        db.flush()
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
    except IntegrityError:
        db.rollback()
        raise AppException(
            message="Another model version was activated for this prediction task. Refresh and try again.",
            status_code=status.HTTP_409_CONFLICT,
            code="active_model_conflict",
        )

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
