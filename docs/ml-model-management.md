# SupportIQ Persistent Model Management & AI Triage (Phase 11)

## 1. Persistent Model Registry (`app/models/model_version.py`)

`ModelVersion` stores registered models in PostgreSQL (`model_versions` table) with:
- Unique `(model_name, version)` constraint.
- Supported architectures: `baseline`, `custom_transformer`, `distilbert`, `distilbert_lora`.
- Server-controlled `artifact_dir` validated to reside inside `MODEL_ARTIFACTS_BASE_DIR` (`ml/checkpoints` by default).
- At most one active model per `label_field` (`intent_label`).

## 2. Admin-Only Model Management API (`app/api/v1/endpoints/models.py`)

All endpoints under `/api/v1/organizations/{organization_id}/models` require `ADMIN` role:
- `POST ""` — Register a new model version (never overwrites existing versions).
- `GET ""` — List registered model versions (never exposes `artifact_dir`).
- `GET /{model_id}` — Retrieve model version details.
- `POST /{model_id}/activate` — Validates local artifacts via `validate_artifacts_exist`, deactivates any previous active model for the same `label_field`, activates the target, records `MODEL_ACTIVATED` in `audit_logs`, and invalidates `PredictionService` cache.
- `POST /{model_id}/deactivate` — Deactivates the model, records `MODEL_DEACTIVATED`, and invalidates cache.

## 3. Inference Cache & Frontend AI Triage

- `PredictionService.predict_with_version` caches loaded models in memory by `(label_field, model_name, version)` and refreshes only when the active DB version changes.
- `ModelsPage.jsx` provides an admin UI for registering, activating (with confirmation), and deactivating models.
- `TicketDetailPage.jsx` provides an advisory **Run AI Triage** action for agents/admins without mutating ticket fields.
