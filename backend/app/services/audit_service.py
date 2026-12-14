import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.models.audit_log import AuditLog


def record_audit_log(
    db: Session,
    *,
    organization_id: uuid.UUID,
    actor_id: uuid.UUID,
    action: str,
    ticket_id: uuid.UUID | None = None,
    previous_value: dict[str, Any] | None = None,
    new_value: dict[str, Any] | None = None,
) -> AuditLog:
    """Create an AuditLog entry in the current database transaction."""
    entry = AuditLog(
        organization_id=organization_id,
        actor_id=actor_id,
        ticket_id=ticket_id,
        action=action,
        previous_value=previous_value,
        new_value=new_value,
    )
    db.add(entry)
    return entry
