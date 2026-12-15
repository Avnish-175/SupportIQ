from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.exceptions import AppException
from app.models.model_version import ModelArchitecture, ModelVersion
from app.models.user import User
from app.schemas.model_version import ModelVersionRegisterRequest
from app.services.model_version_service import register_model_version


def _expected_artifact_dir(artifact_subpath: str) -> Path:
    """Resolve the expected artifact directory and reject paths outside the model root."""
    base_dir = Path(get_settings().MODEL_ARTIFACTS_BASE_DIR).resolve()
    candidate = (base_dir / artifact_subpath).resolve()
    try:
        candidate.relative_to(base_dir)
    except ValueError as exc:
        raise AppException(
            message="Benchmark model artifact location is outside the configured model directory.",
            status_code=400,
            code="invalid_artifact_location",
        ) from exc
    if candidate == base_dir:
        raise AppException(
            message="Benchmark model artifact location must be a child directory.",
            status_code=400,
            code="invalid_artifact_location",
        )
    return candidate


def _validate_existing_registration(
    db: Session, payload: ModelVersionRegisterRequest
) -> ModelVersion:
    """Accept an existing version only when every registration-defining field matches."""
    existing = db.scalar(
        select(ModelVersion).where(
            ModelVersion.model_name == payload.model_name,
            ModelVersion.version == payload.version,
        )
    )
    if existing is None:
        raise AppException(
            message="The benchmark model registration conflicted, but the existing record could not be found.",
            status_code=409,
            code="benchmark_model_registration_conflict",
        )

    expected_dir = _expected_artifact_dir(payload.artifact_subpath)
    actual_dir = Path(existing.artifact_dir).resolve()
    if (
        existing.architecture != payload.architecture
        or existing.label_field != payload.label_field
        or actual_dir != expected_dir
    ):
        raise AppException(
            message=(
                f"Model {payload.model_name!r} version {payload.version!r} already exists "
                "with different architecture, label field, or artifact directory. "
                "Resolve the existing registry record before continuing."
            ),
            status_code=409,
            code="benchmark_model_registration_conflict",
        )
    return existing


def register_benchmark_v2_models(db: Session, admin_user: User) -> list[str]:
    """Idempotently register benchmark v2 DistilBERT and Baseline fallback.

    Existing records are accepted only when their architecture, task, and artifact
    directory exactly match this benchmark definition. This function registers
    models as inactive; activation remains an explicit admin action.
    """
    candidates = [
        ModelVersionRegisterRequest(
            model_name="supportiq-distilbert",
            architecture=ModelArchitecture.DISTILBERT,
            version="supportiq-benchmark-v2",
            artifact_subpath="runs/supportiq-benchmark-v2/distilbert",
            label_field="intent_label",
        ),
        ModelVersionRegisterRequest(
            model_name="supportiq-baseline",
            architecture=ModelArchitecture.BASELINE,
            version="supportiq-benchmark-v2",
            artifact_subpath="runs/supportiq-benchmark-v2/baseline",
            label_field="intent_label",
        ),
    ]
    registered: list[str] = []
    for payload in candidates:
        try:
            model_version = register_model_version(db, admin_user, payload)
        except AppException as exc:
            if exc.code != "model_version_exists":
                raise
            model_version = _validate_existing_registration(db, payload)
        registered.append(f"{model_version.model_name}:{model_version.version}")
    return registered
