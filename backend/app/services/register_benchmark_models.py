from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.model_version import ModelArchitecture
from app.models.user import User
from app.schemas.model_version import ModelVersionRegisterRequest
from app.services.model_version_service import register_model_version


def register_benchmark_v2_models(db: Session, admin_user: User) -> list[str]:
    """Idempotently register supportiq-benchmark-v2 DistilBERT and Baseline fallback."""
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
            mv = register_model_version(db, admin_user, payload)
            registered.append(f"{mv.model_name}:{mv.version}")
        except AppException as exc:
            if exc.code != "model_version_exists":
                raise
    return registered
