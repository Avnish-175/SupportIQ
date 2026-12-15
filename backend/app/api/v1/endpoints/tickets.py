import uuid

from anyio import to_thread
from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import (
    OrganizationContext,
    get_current_user,
    get_organization_context,
    require_admin,
    require_agent,
    require_customer,
)
from app.db.session import get_db
from app.models.ticket import TicketPriority, TicketStatus
from app.models.user import User
from app.schemas.ai_triage import AITriageResponse
from app.schemas.ticket import (
    AuditLogResponse,
    TicketAssignRequest,
    TicketCreateRequest,
    TicketMessageCreateRequest,
    TicketMessageResponse,
    TicketResponse,
    TicketSummaryResponse,
    TicketUpdateRequest,
)
from app.services import ai_triage_service, ticket_service

router = APIRouter(
    prefix="/organizations/{organization_id}/tickets",
    tags=["Tickets"],
)


@router.post(
    "",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_ticket(
    payload: TicketCreateRequest,
    context: OrganizationContext = Depends(require_customer),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Create a new support ticket (CUSTOMER role)."""
    ticket = ticket_service.create_ticket(
        db, context.organization.id, current_user, payload
    )
    return TicketResponse.model_validate(ticket)


@router.get("/summary", response_model=TicketSummaryResponse)
def get_ticket_summary(
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketSummaryResponse:
    """Return organization-scoped ticket analytics summary."""
    return ticket_service.get_ticket_summary(
        db, context.organization.id, current_user, context.membership.role
    )


@router.get("", response_model=list[TicketResponse])
def list_tickets(
    status_filter: TicketStatus | None = Query(default=None, alias="status"),
    assigned_filter: str | None = Query(default=None, alias="assigned"),
    priority_filter: TicketPriority | None = Query(default=None, alias="priority"),
    department_id: uuid.UUID | None = Query(default=None),
    search: str | None = Query(default=None, max_length=200),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[TicketResponse]:
    """List tickets visible to the current user in the organization."""
    tickets = ticket_service.list_tickets(
        db,
        context.organization.id,
        current_user,
        context.membership.role,
        status_filter=status_filter,
        assigned_filter=assigned_filter,
        priority_filter=priority_filter,
        department_id=department_id,
        search=search,
        limit=limit,
        offset=offset,
    )
    return [TicketResponse.model_validate(t) for t in tickets]


@router.get("/{ticket_id}/audit-logs", response_model=list[AuditLogResponse])
def list_ticket_audit_logs(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(require_agent),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AuditLogResponse]:
    """Return audit history for a ticket (AGENT/ADMIN only)."""
    return ticket_service.list_ticket_audit_logs(
        db, context.organization.id, ticket_id, current_user, context.membership.role
    )


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Get a single ticket after checking organization membership and visibility."""
    ticket = ticket_service.get_ticket(
        db, context.organization.id, ticket_id, current_user, context.membership.role
    )
    return TicketResponse.model_validate(ticket)


@router.patch("/{ticket_id}", response_model=TicketResponse)
def update_ticket(
    ticket_id: uuid.UUID,
    payload: TicketUpdateRequest,
    context: OrganizationContext = Depends(require_agent),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Update permitted ticket fields (AGENT/ADMIN only)."""
    ticket = ticket_service.update_ticket(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        payload,
    )
    return TicketResponse.model_validate(ticket)


@router.post("/{ticket_id}/assign", response_model=TicketResponse)
def assign_ticket(
    ticket_id: uuid.UUID,
    payload: TicketAssignRequest,
    context: OrganizationContext = Depends(require_agent),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Assign or reassign a ticket to an agent (AGENT/ADMIN only)."""
    ticket = ticket_service.assign_ticket(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        payload,
    )
    return TicketResponse.model_validate(ticket)


@router.post("/{ticket_id}/resolve", response_model=TicketResponse)
def resolve_ticket(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(require_agent),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Resolve a ticket (AGENT/ADMIN only)."""
    ticket = ticket_service.transition_ticket_status(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        TicketStatus.RESOLVED,
        "TICKET_RESOLVED",
    )
    return TicketResponse.model_validate(ticket)


@router.post("/{ticket_id}/close", response_model=TicketResponse)
def close_ticket(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(require_admin),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Close a ticket (ADMIN only)."""
    ticket = ticket_service.transition_ticket_status(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        TicketStatus.CLOSED,
        "TICKET_CLOSED",
    )
    return TicketResponse.model_validate(ticket)


@router.post("/{ticket_id}/reopen", response_model=TicketResponse)
def reopen_ticket(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketResponse:
    """Reopen a resolved ticket (or closed ticket by ADMIN)."""
    ticket = ticket_service.transition_ticket_status(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        TicketStatus.OPEN,
        "TICKET_REOPENED",
    )
    return TicketResponse.model_validate(ticket)


@router.get("/{ticket_id}/messages", response_model=list[TicketMessageResponse])
def list_messages(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[TicketMessageResponse]:
    """List conversation messages for a ticket (internal notes hidden from customers)."""
    return ticket_service.list_ticket_messages(
        db, context.organization.id, ticket_id, current_user, context.membership.role
    )


@router.post(
    "/{ticket_id}/messages",
    response_model=TicketMessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_message(
    ticket_id: uuid.UUID,
    payload: TicketMessageCreateRequest,
    context: OrganizationContext = Depends(get_organization_context),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> TicketMessageResponse:
    """Post a reply or internal note on a ticket."""
    return ticket_service.create_ticket_message(
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
        payload,
    )


@router.post("/{ticket_id}/ai-triage", response_model=AITriageResponse)
async def ai_triage_ticket(
    ticket_id: uuid.UUID,
    context: OrganizationContext = Depends(require_agent),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AITriageResponse:
    """Run advisory AI intent triage for a ticket (AGENT/ADMIN only)."""
    return await to_thread.run_sync(
        ai_triage_service.run_ticket_ai_triage,
        db,
        context.organization.id,
        ticket_id,
        current_user,
        context.membership.role,
    )
