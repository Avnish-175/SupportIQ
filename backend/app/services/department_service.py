import uuid

from fastapi import status
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.exceptions import AppException
from app.models.department import Department
from app.models.membership import MembershipRole
from app.schemas.department import DepartmentCreateRequest, DepartmentUpdateRequest

DEFAULT_DEPARTMENTS = (
    ("General Support", "General customer inquiries and assistance"),
    ("Technical Support", "Technical troubleshooting and bug reports"),
    ("Billing", "Invoices, payments, and subscription inquiries"),
    ("Account Support", "Account access, profile, and security requests"),
)


def seed_default_departments(db: Session, organization_id: uuid.UUID) -> None:
    """Create initial default departments for a newly created organization."""
    for name, description in DEFAULT_DEPARTMENTS:
        db.add(
            Department(
                organization_id=organization_id,
                name=name,
                description=description,
                is_active=True,
            )
        )


def list_departments(
    db: Session, organization_id: uuid.UUID, role: MembershipRole
) -> list[Department]:
    """List departments for an organization. Admins see all; others see active only."""
    stmt = select(Department).where(Department.organization_id == organization_id)
    if role != MembershipRole.ADMIN:
        stmt = stmt.where(Department.is_active.is_(True))
    stmt = stmt.order_by(Department.name.asc())
    return list(db.scalars(stmt).all())


def create_department(
    db: Session, organization_id: uuid.UUID, payload: DepartmentCreateRequest
) -> Department:
    """Create a new department within an organization."""
    name = payload.name.strip()
    existing = db.scalar(
        select(Department).where(
            Department.organization_id == organization_id,
            Department.name == name,
        )
    )
    if existing is not None:
        raise AppException(
            message="A department with this name already exists in the organization.",
            status_code=status.HTTP_409_CONFLICT,
            code="department_already_exists",
        )

    dept = Department(
        organization_id=organization_id,
        name=name,
        description=payload.description.strip() if payload.description else None,
        is_active=True,
    )
    db.add(dept)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AppException(
            message="A department with this name already exists in the organization.",
            status_code=status.HTTP_409_CONFLICT,
            code="department_already_exists",
        ) from exc
    db.refresh(dept)
    return dept


def update_department(
    db: Session,
    organization_id: uuid.UUID,
    department_id: uuid.UUID,
    payload: DepartmentUpdateRequest,
) -> Department:
    """Update a department's name, description, or active status."""
    dept = db.scalar(
        select(Department).where(
            Department.id == department_id,
            Department.organization_id == organization_id,
        )
    )
    if dept is None:
        raise AppException(
            message="Department not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="department_not_found",
        )

    if payload.name is not None:
        new_name = payload.name.strip()
        if new_name != dept.name:
            duplicate = db.scalar(
                select(Department).where(
                    Department.organization_id == organization_id,
                    Department.name == new_name,
                )
            )
            if duplicate is not None:
                raise AppException(
                    message="A department with this name already exists in the organization.",
                    status_code=status.HTTP_409_CONFLICT,
                    code="department_already_exists",
                )
            dept.name = new_name

    if payload.description is not None:
        dept.description = payload.description.strip()
    if payload.is_active is not None:
        dept.is_active = payload.is_active

    db.add(dept)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise AppException(
            message="A department with this name already exists in the organization.",
            status_code=status.HTTP_409_CONFLICT,
            code="department_already_exists",
        ) from exc
    db.refresh(dept)
    return dept
