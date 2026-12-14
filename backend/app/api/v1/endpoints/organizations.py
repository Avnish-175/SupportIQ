from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    OrganizationContext,
    get_current_user,
    get_organization_context,
    require_admin,
    require_agent,
)
from app.db.session import get_db
from app.models.user import User
from app.schemas.auth import TokenResponse
from app.schemas.membership import (
    AgentAddRequest,
    CustomerRegisterRequest,
    OrganizationMemberResponse,
)
from app.schemas.organization import (
    OrganizationCreateRequest,
    OrganizationResponse,
    OrganizationUpdateRequest,
    OrganizationWithRoleResponse,
)
from app.services import membership_service, organization_service

router = APIRouter(prefix="/organizations", tags=["Organizations"])


@router.post(
    "",
    response_model=OrganizationWithRoleResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_organization(
    payload: OrganizationCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrganizationWithRoleResponse:
    """Create a new organization and assign the creator as ADMIN."""
    return organization_service.create_organization(db, current_user, payload)


@router.get("", response_model=list[OrganizationWithRoleResponse])
def list_organizations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[OrganizationWithRoleResponse]:
    """List organizations accessible to the authenticated user."""
    return organization_service.list_user_organizations(db, current_user)


@router.get("/{organization_id}", response_model=OrganizationWithRoleResponse)
def get_organization(
    context: OrganizationContext = Depends(get_organization_context),
) -> OrganizationWithRoleResponse:
    """View details of an organization the user belongs to."""
    org = context.organization
    return OrganizationWithRoleResponse(
        id=org.id,
        name=org.name,
        slug=org.slug,
        description=org.description,
        is_active=org.is_active,
        created_at=org.created_at,
        updated_at=org.updated_at,
        role=context.membership.role,
    )


@router.patch("/{organization_id}", response_model=OrganizationResponse)
def update_organization(
    payload: OrganizationUpdateRequest,
    context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> OrganizationResponse:
    """Update organization details (ADMIN only)."""
    updated = organization_service.update_organization(
        db, context.organization, payload
    )
    return OrganizationResponse.model_validate(updated)


@router.get(
    "/{organization_id}/members",
    response_model=list[OrganizationMemberResponse],
)
def list_members(
    context: OrganizationContext = Depends(require_agent),
    db: Session = Depends(get_db),
) -> list[OrganizationMemberResponse]:
    """List organization members (AGENT or ADMIN only)."""
    return membership_service.list_organization_members(db, context.organization.id)


@router.post(
    "/{organization_id}/agents",
    response_model=OrganizationMemberResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_agent(
    payload: AgentAddRequest,
    context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> OrganizationMemberResponse:
    """Add an existing registered user as an AGENT (ADMIN only)."""
    return membership_service.add_agent_to_organization(
        db, context.organization, payload
    )


@router.post(
    "/{organization_slug}/customers/register",
    response_model=TokenResponse,
    status_code=status.HTTP_201_CREATED,
)
def register_customer(
    organization_slug: str,
    payload: CustomerRegisterRequest,
    db: Session = Depends(get_db),
) -> TokenResponse:
    """Publicly register a customer against an active organization by slug."""
    return membership_service.register_customer_for_organization(
        db, organization_slug, payload
    )
