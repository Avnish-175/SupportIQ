# SupportIQ Database Design

Target Database: **PostgreSQL 16+** with **SQLAlchemy 2** and **Alembic**.

## Planned Entities

1. **`organizations`**
   - `id` (UUID, PK), `name`, `slug` (unique), `created_at`, `updated_at`
   - Root tenant entity for multi-tenant isolation.

2. **`users`**
   - `id` (UUID, PK), `email` (unique), `hashed_password`, `full_name`, `is_active`, `created_at`, `updated_at`
   - Global user identity.

3. **`memberships`**
   - `id` (UUID, PK), `user_id` (FK -> `users.id`), `organization_id` (FK -> `organizations.id`), `role` (enum: `admin`, `agent`, `viewer`), `created_at`
   - Links users to organizations with role-based permissions.

4. **`departments`**
   - `id` (UUID, PK), `organization_id` (FK -> `organizations.id`), `name`, `description`, `created_at`
   - Organizational units for ticket routing (e.g., Billing, Technical Support).

5. **`tickets`**
   - `id` (UUID, PK), `organization_id` (FK -> `organizations.id`), `department_id` (FK -> `departments.id`, nullable), `requester_id` (FK -> `users.id`), `subject`, `status`, `priority`, `created_at`, `updated_at`
   - Core support ticket entity.

6. **`ticket_messages`**
   - `id` (UUID, PK), `ticket_id` (FK -> `tickets.id`), `organization_id` (FK -> `organizations.id`), `sender_id` (FK -> `users.id`), `body`, `is_internal_note`, `created_at`
   - Conversation thread for a ticket.

7. **`ticket_assignments`**
   - `id` (UUID, PK), `ticket_id` (FK -> `tickets.id`), `organization_id` (FK -> `organizations.id`), `assignee_id` (FK -> `users.id`), `assigned_by_id` (FK -> `users.id`), `assigned_at`
   - Tracks current and historical ticket ownership.

8. **`ai_predictions`**
   - `id` (UUID, PK), `ticket_id` (FK -> `tickets.id`), `organization_id` (FK -> `organizations.id`), `model_version_id` (FK -> `model_versions.id`), `predicted_department`, `predicted_priority`, `confidence_score`, `created_at`
   - Stores ML inference results for auditability and feedback loops.

9. **`model_versions`**
   - `id` (UUID, PK), `name`, `version`, `base_model`, `artifact_path`, `metrics_json`, `is_active`, `created_at`
   - Registry of trained Transformer/PEFT models.

10. **`audit_logs`**
    - `id` (UUID, PK), `organization_id` (FK -> `organizations.id`), `actor_id` (FK -> `users.id`), `action`, `resource_type`, `resource_id`, `metadata_json`, `created_at`
    - Immutable log of security and operational events.
