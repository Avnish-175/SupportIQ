import re
import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.membership import Membership, MembershipRole
from app.models.organization import Organization
from app.models.user import User
from app.schemas.organization import (
    OrganizationCreateRequest,
    OrganizationUpdateRequest,
    OrganizationWithRoleResponse,
)
from app.services.department_service import seed_default_departments

SLUG_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _generate_slug(name: str) -> str:
    """Generate a URL-safe slug from an organization name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.strip().lower()).strip("-")
    slug = slug[:120].strip("-")
    if not slug:
        raise AppException(
            message="Unable to generate a valid slug from the organization name.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_slug",
        )
    return slug


def _validate_slug(slug: str) -> str:
    """Normalize and validate an organization slug."""
    normalized = slug.strip().lower()
    if not SLUG_PATTERN.fullmatch(normalized):
        raise AppException(
            message="Slug must contain only lowercase letters, numbers, and hyphens.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_slug",
        )
    return normalized


def create_organization(
    db: Session, creator: User, payload: OrganizationCreateRequest
) -> OrganizationWithRoleResponse:
    """Create an organization and assign the creator as ADMIN in one transaction."""
    slug = _validate_slug(payload.slug) if payload.slug else _generate_slug(payload.name)

    existing = db.scalar(select(Organization).where(Organization.slug == slug))
    if existing is not None:
        raise AppException(
            message="An organization with this slug already exists.",
            status_code=status.HTTP_409_CONFLICT,
            code="slug_already_exists",
        )

    org = Organization(
        name=payload.name,
        slug=slug,
        description=payload.description.strip() if payload.description else None,
        is_active=True,
    )
    db.add(org)
    try:
        db.flush()
        membership = Membership(
            user_id=creator.id,
            organization_id=org.id,
            role=MembershipRole.ADMIN,
            is_active=True,
        )
        db.add(membership)
        seed_default_departments(db, org.id)
        db.commit()
        db.refresh(org)
    except IntegrityError:
        db.rollback()
        # The unique slug constraint is authoritative under concurrent requests.
        raise AppException(
            message="An organization with this slug already exists.",
            status_code=status.HTTP_409_CONFLICT,
            code="slug_already_exists",
        )

    return OrganizationWithRoleResponse(
        id=org.id,
        name=org.name,
        slug=org.slug,
        description=org.description,
        is_active=org.is_active,
        created_at=org.created_at,
        updated_at=org.updated_at,
        role=MembershipRole.ADMIN,
    )


def list_user_organizations(
    db: Session, user: User
) -> list[OrganizationWithRoleResponse]:
    """List all active organizations the authenticated user belongs to."""
    rows = db.execute(
        select(Organization, Membership.role)
        .join(Membership, Membership.organization_id == Organization.id)
        .where(
            Membership.user_id == user.id,
            Membership.is_active.is_(True),
            Organization.is_active.is_(True),
        )
        .order_by(Organization.created_at.desc())
    ).all()

    return [
        OrganizationWithRoleResponse(
            id=org.id,
            name=org.name,
            slug=org.slug,
            description=org.description,
            is_active=org.is_active,
            created_at=org.created_at,
            updated_at=org.updated_at,
            role=role,
        )
        for org, role in rows
    ]


def update_organization(
    db: Session,
    organization: Organization,
    payload: OrganizationUpdateRequest,
) -> Organization:
    """Update organization details."""
    if payload.name is not None:
        organization.name = payload.name
    if payload.description is not None:
        organization.description = payload.description.strip() or None
    if payload.is_active is not None:
        organization.is_active = payload.is_active

    db.add(organization)
    db.commit()
    db.refresh(organization)
    return organization
