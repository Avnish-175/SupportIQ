import uuid
from dataclasses import dataclass

import jwt
from fastapi import Depends, Path, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.membership import Membership, MembershipRole
from app.models.organization import Organization
from app.models.user import User

bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class OrganizationContext:
    """Verified organization and membership context for the current request."""

    organization: Organization
    membership: Membership


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Validate JWT Bearer token and return the active authenticated user."""
    if credentials is None or not credentials.credentials:
        raise AppException(
            message="Authentication required.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="not_authenticated",
        )

    try:
        payload = decode_access_token(credentials.credentials)
        subject = payload.get("sub")
        if not subject:
            raise ValueError("Missing subject claim")
        user_id = uuid.UUID(str(subject))
    except (jwt.PyJWTError, ValueError):
        raise AppException(
            message="Invalid or expired authentication token.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="invalid_token",
        )

    user = db.scalar(select(User).where(User.id == user_id))
    if user is None or not user.is_active:
        raise AppException(
            message="Invalid or expired authentication token.",
            status_code=status.HTTP_401_UNAUTHORIZED,
            code="invalid_token",
        )

    return user


def get_organization_context(
    organization_id: uuid.UUID = Path(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> OrganizationContext:
    """Verify the organization exists and the user holds an active membership."""
    org = db.scalar(
        select(Organization).where(
            Organization.id == organization_id,
            Organization.is_active.is_(True),
        )
    )
    if org is None:
        raise AppException(
            message="Organization not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="organization_not_found",
        )

    membership = db.scalar(
        select(Membership).where(
            Membership.user_id == current_user.id,
            Membership.organization_id == org.id,
            Membership.is_active.is_(True),
        )
    )
    if membership is None:
        raise AppException(
            message="You do not have access to this organization.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="organization_access_denied",
        )

    return OrganizationContext(organization=org, membership=membership)


def require_roles(*allowed_roles: MembershipRole):
    """Dependency factory enforcing one of the allowed organization roles."""

    def _role_dependency(
        context: OrganizationContext = Depends(get_organization_context),
    ) -> OrganizationContext:
        if context.membership.role not in allowed_roles:
            raise AppException(
                message="Insufficient permissions for this organization.",
                status_code=status.HTTP_403_FORBIDDEN,
                code="insufficient_permissions",
            )
        return context

    return _role_dependency


require_admin = require_roles(MembershipRole.ADMIN)
require_agent = require_roles(MembershipRole.AGENT, MembershipRole.ADMIN)
require_customer = require_roles(MembershipRole.CUSTOMER)


def require_platform_admin(
    current_user: User = Depends(get_current_user),
) -> User:
    """Require platform-administrator privileges (distinct from org ADMIN)."""
    if not current_user.is_platform_admin:
        raise AppException(
            message="Platform administrator privileges are required.",
            status_code=status.HTTP_403_FORBIDDEN,
            code="platform_admin_required",
        )
    return current_user
