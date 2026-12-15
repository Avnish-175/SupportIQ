import uuid
from collections import Counter
from datetime import datetime, timezone

from fastapi import status
from sqlalchemy import cast, func, or_, select, String
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.audit_log import AuditLog
from app.models.department import Department
from app.models.membership import Membership, MembershipRole
from app.models.organization import Organization
from app.models.ticket import Ticket, TicketPriority, TicketStatus
from app.models.ticket_assignment import TicketAssignment
from app.models.ticket_message import MessageType, TicketMessage
from app.models.user import User
from app.schemas.ticket import (
    AuditLogResponse,
    TicketAssignRequest,
    TicketCreateRequest,
    TicketMessageCreateRequest,
    TicketMessageResponse,
    TicketSummaryResponse,
    TicketUpdateRequest,
)
from app.services.audit_service import record_audit_log

ALLOWED_TRANSITIONS: dict[TicketStatus, set[TicketStatus]] = {
    TicketStatus.OPEN: {
        TicketStatus.IN_PROGRESS,
        TicketStatus.WAITING_FOR_CUSTOMER,
        TicketStatus.RESOLVED,
        TicketStatus.CLOSED,
    },
    TicketStatus.IN_PROGRESS: {
        TicketStatus.OPEN,
        TicketStatus.WAITING_FOR_CUSTOMER,
        TicketStatus.RESOLVED,
        TicketStatus.CLOSED,
    },
    TicketStatus.WAITING_FOR_CUSTOMER: {
        TicketStatus.IN_PROGRESS,
        TicketStatus.RESOLVED,
        TicketStatus.CLOSED,
    },
    TicketStatus.RESOLVED: {
        TicketStatus.OPEN,
        TicketStatus.CLOSED,
    },
    TicketStatus.CLOSED: {
        TicketStatus.OPEN,
    },
}


def _validate_department(
    db: Session, organization_id: uuid.UUID, department_id: uuid.UUID
) -> Department:
    dept = db.scalar(
        select(Department).where(
            Department.id == department_id,
            Department.organization_id == organization_id,
            Department.is_active.is_(True),
        )
    )
    if dept is None:
        raise AppException(
            message="Department not found or inactive in this organization.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="department_not_found",
        )
    return dept


def _validate_agent_membership(
    db: Session, organization_id: uuid.UUID, agent_id: uuid.UUID
) -> Membership:
    membership = db.scalar(
        select(Membership).where(
            Membership.user_id == agent_id,
            Membership.organization_id == organization_id,
            Membership.is_active.is_(True),
            Membership.role.in_([MembershipRole.AGENT, MembershipRole.ADMIN]),
        )
    )
    if membership is None:
        raise AppException(
            message="Target user is not an active agent or admin in this organization.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_agent",
        )
    return membership


def _get_ticket_in_org(
    db: Session, organization_id: uuid.UUID, ticket_id: uuid.UUID
) -> Ticket:
    ticket = db.scalar(
        select(Ticket).where(
            Ticket.id == ticket_id,
            Ticket.organization_id == organization_id,
        )
    )
    if ticket is None:
        raise AppException(
            message="Ticket not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="ticket_not_found",
        )
    return ticket


def _ensure_ticket_visibility(
    ticket: Ticket, user: User, role: MembershipRole
) -> None:
    if role == MembershipRole.CUSTOMER and ticket.customer_id != user.id:
        raise AppException(
            message="You do not have permission to access this ticket.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="ticket_access_denied",
        )
    if (
        role == MembershipRole.AGENT
        and ticket.assigned_agent_id is not None
        and ticket.assigned_agent_id != user.id
    ):
        raise AppException(
            message="You do not have permission to access this ticket.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="ticket_access_denied",
        )


def _apply_status_transition(
    ticket: Ticket, new_status: TicketStatus, role: MembershipRole
) -> None:
    if new_status == ticket.status:
        return
    if new_status not in ALLOWED_TRANSITIONS.get(ticket.status, set()):
        raise AppException(
            message=f"Cannot transition ticket from {ticket.status.value} to {new_status.value}.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_status_transition",
        )
    if ticket.status == TicketStatus.CLOSED and new_status == TicketStatus.OPEN:
        if role != MembershipRole.ADMIN:
            raise AppException(
                message="Only administrators can reopen closed tickets.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="insufficient_permissions",
            )

    now = datetime.now(timezone.utc)
    ticket.status = new_status
    if new_status == TicketStatus.RESOLVED:
        ticket.resolved_at = now
        ticket.closed_at = None
    elif new_status == TicketStatus.CLOSED:
        if ticket.resolved_at is None:
            ticket.resolved_at = now
        ticket.closed_at = now
    elif new_status == TicketStatus.OPEN:
        ticket.resolved_at = None
        ticket.closed_at = None


def create_ticket(
    db: Session,
    organization_id: uuid.UUID,
    customer: User,
    payload: TicketCreateRequest,
) -> Ticket:
    """Create a new support ticket for a customer within an organization."""
    # Serialize ticket-number allocation per organization. Locking the parent
    # organization row makes MAX + 1 safe across concurrent ticket creations.
    locked_org_id = db.scalar(
        select(Organization.id)
        .where(Organization.id == organization_id)
        .with_for_update()
    )
    if locked_org_id is None:
        raise AppException(
            message="Organization not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="organization_not_found",
        )

    if payload.department_id is not None:
        _validate_department(db, organization_id, payload.department_id)

    next_number = (
        db.scalar(
            select(func.coalesce(func.max(Ticket.ticket_number), 0) + 1).where(
                Ticket.organization_id == organization_id
            )
        )
        or 1
    )

    ticket = Ticket(
        organization_id=organization_id,
        ticket_number=next_number,
        subject=payload.subject,
        description=payload.description,
        status=TicketStatus.OPEN,
        priority=TicketPriority.MEDIUM,
        category=payload.category,
        customer_id=customer.id,
        department_id=payload.department_id,
    )
    db.add(ticket)
    db.flush()

    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=customer.id,
        ticket_id=ticket.id,
        action="TICKET_CREATED",
        new_value={
            "ticket_number": ticket.ticket_number,
            "status": ticket.status.value,
            "priority": ticket.priority.value,
        },
    )
    db.commit()
    db.refresh(ticket)
    return ticket


def _apply_visibility_scope(
    stmt, organization_id: uuid.UUID, user: User, role: MembershipRole, assigned_filter: str | None = None
):
    stmt = stmt.where(Ticket.organization_id == organization_id)
    if role == MembershipRole.CUSTOMER:
        stmt = stmt.where(Ticket.customer_id == user.id)
    elif role == MembershipRole.AGENT:
        if assigned_filter == "mine":
            stmt = stmt.where(Ticket.assigned_agent_id == user.id)
        elif assigned_filter == "unassigned":
            stmt = stmt.where(Ticket.assigned_agent_id.is_(None))
        else:
            stmt = stmt.where(
                or_(
                    Ticket.assigned_agent_id == user.id,
                    Ticket.assigned_agent_id.is_(None),
                )
            )
    return stmt


def list_tickets(
    db: Session,
    organization_id: uuid.UUID,
    user: User,
    role: MembershipRole,
    status_filter: TicketStatus | None = None,
    assigned_filter: str | None = None,
    priority_filter: TicketPriority | None = None,
    department_id: uuid.UUID | None = None,
    search: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Ticket]:
    """List tickets visible to the current user with search, filters, and pagination."""
    stmt = _apply_visibility_scope(
        select(Ticket), organization_id, user, role, assigned_filter
    )

    if status_filter is not None:
        stmt = stmt.where(Ticket.status == status_filter)
    if priority_filter is not None:
        stmt = stmt.where(Ticket.priority == priority_filter)
    if department_id is not None:
        stmt = stmt.where(Ticket.department_id == department_id)
    if search and search.strip():
        term = f"%{search.strip()}%"
        stmt = stmt.where(
            or_(
                Ticket.subject.ilike(term),
                Ticket.description.ilike(term),
                cast(Ticket.ticket_number, String).ilike(term),
            )
        )

    stmt = stmt.order_by(Ticket.created_at.desc()).offset(offset).limit(limit)
    return list(db.scalars(stmt).all())


def get_ticket_summary(
    db: Session,
    organization_id: uuid.UUID,
    user: User,
    role: MembershipRole,
) -> TicketSummaryResponse:
    """Compute organization-scoped ticket analytics for the dashboard."""
    stmt = _apply_visibility_scope(select(Ticket), organization_id, user, role)
    tickets = list(db.scalars(stmt).all())

    dept_rows = db.execute(
        select(Department.id, Department.name).where(
            Department.organization_id == organization_id
        )
    ).all()
    dept_names = {dept_id: name for dept_id, name in dept_rows}

    status_counts = Counter(t.status.value for t in tickets)
    priority_counts = Counter(t.priority.value for t in tickets)
    dept_counts = Counter(
        dept_names.get(t.department_id, "Unassigned")
        if t.department_id
        else "Unassigned"
        for t in tickets
    )
    daily_counts = Counter(t.created_at.date().isoformat() for t in tickets)

    return TicketSummaryResponse(
        total=len(tickets),
        open=status_counts.get(TicketStatus.OPEN.value, 0),
        in_progress=status_counts.get(TicketStatus.IN_PROGRESS.value, 0),
        waiting_for_customer=status_counts.get(
            TicketStatus.WAITING_FOR_CUSTOMER.value, 0
        ),
        resolved=status_counts.get(TicketStatus.RESOLVED.value, 0),
        closed=status_counts.get(TicketStatus.CLOSED.value, 0),
        unassigned=sum(1 for t in tickets if t.assigned_agent_id is None),
        by_status=[
            {"name": s.value, "count": status_counts.get(s.value, 0)}
            for s in TicketStatus
        ],
        by_priority=[
            {"name": p.value, "count": priority_counts.get(p.value, 0)}
            for p in TicketPriority
        ],
        by_department=[
            {"name": name, "count": count}
            for name, count in sorted(dept_counts.items())
        ],
        daily_trend=[
            {"date": day, "count": count}
            for day, count in sorted(daily_counts.items())[-14:]
        ],
    )


def list_ticket_audit_logs(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    user: User,
    role: MembershipRole,
) -> list[AuditLogResponse]:
    """Return chronological audit history for a ticket."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, user, role)

    rows = db.execute(
        select(AuditLog, User.full_name)
        .join(User, User.id == AuditLog.actor_id)
        .where(
            AuditLog.organization_id == organization_id,
            AuditLog.ticket_id == ticket.id,
        )
        .order_by(AuditLog.created_at.desc())
    ).all()

    return [
        AuditLogResponse(
            id=log.id,
            action=log.action,
            actor_id=log.actor_id,
            actor_name=actor_name,
            previous_value=log.previous_value,
            new_value=log.new_value,
            created_at=log.created_at,
        )
        for log, actor_name in rows
    ]


def get_ticket(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    user: User,
    role: MembershipRole,
) -> Ticket:
    """Retrieve a single ticket after verifying organization and role visibility."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, user, role)
    return ticket


def update_ticket(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    actor: User,
    role: MembershipRole,
    payload: TicketUpdateRequest,
) -> Ticket:
    """Update permitted ticket fields (AGENT/ADMIN only)."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, actor, role)

    if payload.priority is not None and payload.priority != ticket.priority:
        prev = ticket.priority.value
        ticket.priority = payload.priority
        record_audit_log(
            db,
            organization_id=organization_id,
            actor_id=actor.id,
            ticket_id=ticket.id,
            action="PRIORITY_CHANGED",
            previous_value={"priority": prev},
            new_value={"priority": payload.priority.value},
        )

    if "department_id" in payload.model_fields_set:
        new_department_id = payload.department_id
        if new_department_id is not None:
            _validate_department(db, organization_id, new_department_id)
        if new_department_id != ticket.department_id:
            prev_dept = str(ticket.department_id) if ticket.department_id else None
            ticket.department_id = new_department_id
            record_audit_log(
                db,
                organization_id=organization_id,
                actor_id=actor.id,
                ticket_id=ticket.id,
                action="DEPARTMENT_CHANGED",
                previous_value={"department_id": prev_dept},
                new_value={
                    "department_id": str(new_department_id)
                    if new_department_id is not None
                    else None
                },
            )

    if payload.category is not None:
        category = payload.category.strip()
        if not category:
            raise AppException(
                message="Category cannot be empty or whitespace-only.",
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                code="invalid_category",
            )
        ticket.category = category

    if payload.status is not None and payload.status != ticket.status:
        if payload.status == TicketStatus.CLOSED and role != MembershipRole.ADMIN:
            raise AppException(
                message="Only administrators can close tickets.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="insufficient_permissions",
            )
        prev_status = ticket.status.value
        _apply_status_transition(ticket, payload.status, role)
        record_audit_log(
            db,
            organization_id=organization_id,
            actor_id=actor.id,
            ticket_id=ticket.id,
            action="STATUS_CHANGED",
            previous_value={"status": prev_status},
            new_value={"status": payload.status.value},
        )

    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ticket


def assign_ticket(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    actor: User,
    role: MembershipRole,
    payload: TicketAssignRequest,
) -> Ticket:
    """Assign or reassign a ticket to an active agent or admin in the same org."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, actor, role)
    _validate_agent_membership(db, organization_id, payload.agent_id)

    prev_agent = str(ticket.assigned_agent_id) if ticket.assigned_agent_id else None
    previous_status = ticket.status
    ticket.assigned_agent_id = payload.agent_id
    if ticket.status == TicketStatus.OPEN:
        ticket.status = TicketStatus.IN_PROGRESS

    assignment = TicketAssignment(
        ticket_id=ticket.id,
        assigned_agent_id=payload.agent_id,
        assigned_by_id=actor.id,
        reason=payload.reason.strip() if payload.reason else None,
    )
    db.add(assignment)

    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=actor.id,
        ticket_id=ticket.id,
        action="TICKET_ASSIGNED",
        previous_value={"assigned_agent_id": prev_agent},
        new_value={"assigned_agent_id": str(payload.agent_id)},
    )
    if ticket.status != previous_status:
        record_audit_log(
            db,
            organization_id=organization_id,
            actor_id=actor.id,
            ticket_id=ticket.id,
            action="STATUS_CHANGED",
            previous_value={"status": previous_status.value},
            new_value={"status": ticket.status.value},
        )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ticket


def transition_ticket_status(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    actor: User,
    role: MembershipRole,
    target_status: TicketStatus,
    audit_action: str,
) -> Ticket:
    """Transition a ticket to RESOLVED, CLOSED, or OPEN (reopen) with audit logging."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, actor, role)

    if role == MembershipRole.CUSTOMER and target_status != TicketStatus.OPEN:
        raise AppException(
            message="Customers can only reopen resolved tickets.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="insufficient_permissions",
        )

    prev_status = ticket.status.value
    _apply_status_transition(ticket, target_status, role)

    record_audit_log(
        db,
        organization_id=organization_id,
        actor_id=actor.id,
        ticket_id=ticket.id,
        action=audit_action,
        previous_value={"status": prev_status},
        new_value={"status": target_status.value},
    )
    db.add(ticket)
    db.commit()
    db.refresh(ticket)
    return ticket


def list_ticket_messages(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    user: User,
    role: MembershipRole,
) -> list[TicketMessageResponse]:
    """List conversation messages for a ticket, excluding internal notes for customers."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, user, role)

    stmt = (
        select(TicketMessage, User.full_name)
        .join(User, User.id == TicketMessage.sender_id)
        .where(TicketMessage.ticket_id == ticket.id)
    )
    if role == MembershipRole.CUSTOMER:
        stmt = stmt.where(TicketMessage.message_type != MessageType.INTERNAL_NOTE)

    stmt = stmt.order_by(TicketMessage.created_at.asc())
    rows = db.execute(stmt).all()

    return [
        TicketMessageResponse(
            id=msg.id,
            ticket_id=msg.ticket_id,
            sender_id=msg.sender_id,
            sender_name=sender_name,
            body=msg.body,
            message_type=msg.message_type,
            created_at=msg.created_at,
            updated_at=msg.updated_at,
        )
        for msg, sender_name in rows
    ]


def create_ticket_message(
    db: Session,
    organization_id: uuid.UUID,
    ticket_id: uuid.UUID,
    sender: User,
    role: MembershipRole,
    payload: TicketMessageCreateRequest,
) -> TicketMessageResponse:
    """Create a reply or internal note on a ticket."""
    ticket = _get_ticket_in_org(db, organization_id, ticket_id)
    _ensure_ticket_visibility(ticket, sender, role)

    if role == MembershipRole.CUSTOMER:
        if payload.message_type == MessageType.INTERNAL_NOTE:
            raise AppException(
                message="Customers cannot create internal notes.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="insufficient_permissions",
            )
        if ticket.status == TicketStatus.RESOLVED:
            raise AppException(
                message="Reopen the resolved ticket before replying.",
                status_code=status.HTTP_409_CONFLICT,
                code="ticket_reopen_required",
            )
        if ticket.status == TicketStatus.CLOSED:
            raise AppException(
                message="This ticket is closed. Contact an administrator to reopen it.",
                status_code=status.HTTP_409_CONFLICT,
                code="ticket_closed",
            )
        msg_type = MessageType.CUSTOMER_REPLY
    else:
        if ticket.status == TicketStatus.CLOSED and payload.message_type != MessageType.INTERNAL_NOTE:
            raise AppException(
                message="Reopen the closed ticket before sending an ordinary reply.",
                status_code=status.HTTP_409_CONFLICT,
                code="ticket_reopen_required",
            )
        if payload.message_type == MessageType.INTERNAL_NOTE:
            msg_type = MessageType.INTERNAL_NOTE
        else:
            msg_type = MessageType.AGENT_REPLY

    msg = TicketMessage(
        ticket_id=ticket.id,
        sender_id=sender.id,
        body=payload.body,
        message_type=msg_type,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)

    return TicketMessageResponse(
        id=msg.id,
        ticket_id=msg.ticket_id,
        sender_id=msg.sender_id,
        sender_name=sender.full_name,
        body=msg.body,
        message_type=msg.message_type,
        created_at=msg.created_at,
        updated_at=msg.updated_at,
    )
