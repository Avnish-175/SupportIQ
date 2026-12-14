import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    OrganizationContext,
    get_organization_context,
    require_admin,
)
from app.db.session import get_db
from app.schemas.department import (
    DepartmentCreateRequest,
    DepartmentResponse,
    DepartmentUpdateRequest,
)
from app.services import department_service

router = APIRouter(
    prefix="/organizations/{organization_id}/departments",
    tags=["Departments"],
)


@router.post(
    "",
    response_model=DepartmentResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_department(
    payload: DepartmentCreateRequest,
    context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> DepartmentResponse:
    """Create a department in the organization (ADMIN only)."""
    dept = department_service.create_department(db, context.organization.id, payload)
    return DepartmentResponse.model_validate(dept)


@router.get("", response_model=list[DepartmentResponse])
def list_departments(
    context: OrganizationContext = Depends(get_organization_context),
    db: Session = Depends(get_db),
) -> list[DepartmentResponse]:
    """List departments in the organization."""
    depts = department_service.list_departments(
        db, context.organization.id, context.membership.role
    )
    return [DepartmentResponse.model_validate(d) for d in depts]


@router.patch("/{department_id}", response_model=DepartmentResponse)
def update_department(
    department_id: uuid.UUID,
    payload: DepartmentUpdateRequest,
    context: OrganizationContext = Depends(require_admin),
    db: Session = Depends(get_db),
) -> DepartmentResponse:
    """Update a department (ADMIN only)."""
    dept = department_service.update_department(
        db, context.organization.id, department_id, payload
    )
    return DepartmentResponse.model_validate(dept)
