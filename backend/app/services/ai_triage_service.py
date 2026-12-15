import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.ai_prediction import AIPrediction
from app.models.membership import MembershipRole
from app.models.model_version import ModelVersion
from app.models.user import User
from app.schemas.ai_triage import AITriageCandidate, AITriageResponse
from app.services import model_version_service, ticket_service
from app.services.audit_service import record_audit_log
from ml.inference import ModelUnavailableError, get_prediction_service


def run_ticket_ai_triage(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    actor: User,
    role: MembershipRole,
    *,
    top_k: int = 3,
) -> AITriageResponse:
    """Run advisory AI intent triage for a ticket without modifying ticket fields."""
    ticket = ticket_service.get_ticket(db, organization_id, ticket_id, actor, role)

    active_mv = db.scalar(
        select(ModelVersion).where(
            ModelVersion.label_field == "intent_label",
            ModelVersion.is_active.is_(True),
        )
    )
    if active_mv is None:
        raise AppException(
            message="AI triage model is currently unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="model_unavailable",
        )

    try:
        # Revalidate the persisted path on every metadata refresh, not only at
        # activation, so a changed configuration or tampered DB value is rejected.
        version_info = model_version_service.to_model_version_info(active_mv)
        prediction = get_prediction_service().predict_with_version(
            version_info,
            subject=ticket.subject,
            description=ticket.description,
            top_k=top_k,
        )
    except ModelUnavailableError:
        raise AppException(
            message="AI triage model is currently unavailable.",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            code="model_unavailable",
        )
    except Exception:
        raise AppException(
            message="AI triage failed to process this ticket.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="inference_error",
        )

    db.add(
        AIPrediction(
            organization_id=organization_id,
            ticket_id=ticket.id,
            model_version_id=active_mv.id,
            predicted_intent=prediction.predicted_intent,
            suggested_department=prediction.suggested_department,
            confidence_score=prediction.confidence,
            predicted_at=prediction.predicted_at,
        )
    )
    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=actor.id,
        ticket_id=ticket.id,
        action="AI_TRIAGE_SUGGESTED",
        new_value={
            "predicted_intent": prediction.predicted_intent,
            "confidence": prediction.confidence,
            "suggested_department": prediction.suggested_department,
            "model_name": prediction.model_name,
            "model_version": prediction.model_version,
        },
    )
    db.commit()

    return AITriageResponse(
        ticket_id=ticket.id,
        predicted_intent=prediction.predicted_intent,
        confidence=prediction.confidence,
        top_k=[
            AITriageCandidate(label=c.label, confidence=c.confidence)
            for c in prediction.top_k
        ],
        suggested_department=prediction.suggested_department,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        predicted_at=prediction.predicted_at,
    )
