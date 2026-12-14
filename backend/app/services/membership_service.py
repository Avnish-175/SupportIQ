import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.core.security import (
    create_access_token,
    hash_password,
    normalize_email,
    verify_password,
)
from app.models.membership import Membership, MembershipRole
from app.models.organization import Organization
from app.models.user import User
from app.schemas.auth import TokenResponse, UserResponse
from app.schemas.membership import (
    AgentAddRequest,
    CustomerRegisterRequest,
    OrganizationMemberResponse,
)


def list_organization_members(
    db: Session, organization_id: uuid.UUID
) -> list[OrganizationMemberResponse]:
    """List all memberships for an organization."""
    rows = db.execute(
        select(Membership, User)
        .join(User, User.id == Membership.user_id)
        .where(Membership.organization_id == organization_id)
        .order_by(Membership.joined_at.asc())
    ).all()

    return [
        OrganizationMemberResponse(
            membership_id=membership.id,
            user_id=user.id,
            full_name=user.full_name,
            email=user.email,
            role=membership.role,
            is_active=membership.is_active,
            joined_at=membership.joined_at,
        )
        for membership, user in rows
    ]


def add_agent_to_organization(
    db: Session, organization: Organization, payload: AgentAddRequest
) -> OrganizationMemberResponse:
    """Add an existing registered user as an AGENT in the organization."""
    normalized = normalize_email(str(payload.email))
    user = db.scalar(select(User).where(User.email == normalized))
    if user is None or not user.is_active:
        raise AppException(
            message="No active user found with the provided email.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="user_not_found",
        )

    existing = db.scalar(
        select(Membership).where(
            Membership.user_id == user.id,
            Membership.organization_id == organization.id,
        )
    )
    if existing is not None:
        raise AppException(
            message="User is already a member of this organization.",
            status_code=status.HTTP_409_CONFLICT,
            code="membership_already_exists",
        )

    membership = Membership(
        user_id=user.id,
        organization_id=organization.id,
        role=MembershipRole.AGENT,
        is_active=True,
    )
    db.add(membership)
    try:
        db.commit()
        db.refresh(membership)
    except IntegrityError:
        db.rollback()
        raise AppException(
            message="User is already a member of this organization.",
            status_code=status.HTTP_409_CONFLICT,
            code="membership_already_exists",
        )

    return OrganizationMemberResponse(
        membership_id=membership.id,
        user_id=user.id,
        full_name=user.full_name,
        email=user.email,
        role=membership.role,
        is_active=membership.is_active,
        joined_at=membership.joined_at,
    )


def register_customer_for_organization(
    db: Session, organization_slug: str, payload: CustomerRegisterRequest
) -> TokenResponse:
    """Publicly register a customer for an active organization by slug."""
    org = db.scalar(
        select(Organization).where(
            Organization.slug == organization_slug.strip().lower(),
            Organization.is_active.is_(True),
        )
    )
    if org is None:
        raise AppException(
            message="Organization not found or inactive.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="organization_not_found",
        )

    normalized = normalize_email(str(payload.email))
    user = db.scalar(select(User).where(User.email == normalized))

    if user is not None:
        # Verify password before reusing an existing account to prevent account takeover.
        if not user.is_active or not verify_password(
            payload.password, user.hashed_password
        ):
            raise AppException(
                message="Unable to complete customer registration with the provided credentials.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="registration_failed",
            )

        existing_membership = db.scalar(
            select(Membership).where(
                Membership.user_id == user.id,
                Membership.organization_id == org.id,
            )
        )
        if existing_membership is not None:
            raise AppException(
                message="Unable to complete customer registration with the provided credentials.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="registration_failed",
            )

    try:
        if user is None:
            user = User(
                full_name=payload.full_name,
                email=normalized,
                hashed_password=hash_password(payload.password),
                is_active=True,
                is_verified=False,
            )
            db.add(user)
            db.flush()

        membership = Membership(
            user_id=user.id,
            organization_id=org.id,
            role=MembershipRole.CUSTOMER,
            is_active=True,
        )
        db.add(membership)
        db.commit()
        db.refresh(user)
    except IntegrityError:
        db.rollback()
        # Covers concurrent account creation and duplicate membership attempts.
        raise AppException(
            message="Unable to complete customer registration with the provided credentials.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="registration_failed",
        )

    token = create_access_token(subject=str(user.id))
    return TokenResponse(access_token=token, user=UserResponse.model_validate(user))
