# SupportIQ — Persistent Model Management & AI Triage

## Model version lifecycle

SupportIQ stores model metadata in PostgreSQL's `model_versions` table. Each row records the model name, supported architecture, immutable version identifier, server-resolved artifact directory, prediction task (`label_field`), activation state, creation timestamp, and creator.

Supported architectures:
- `baseline`
- `custom_transformer`
- `distilbert`
- `distilbert_lora`

The database enforces a unique `(model_name, version)` pair and a PostgreSQL partial unique index that permits at most one active version for each `label_field`. Registering a version never overwrites an existing version. Registering does not activate or load it.

## Registration and artifact restrictions

An administrator registers a model using an artifact subdirectory, not an absolute path. The backend resolves that subdirectory against `MODEL_ARTIFACTS_BASE_DIR` (default: `ml/checkpoints`) and rejects paths that resolve outside the configured root, resolve to the root itself, or contain only whitespace.

Activation and each inference metadata refresh re-resolve the persisted path and verify that it remains a child of the configured root. Required local files are checked by the existing inference artifact validator. No API accepts arbitrary filesystem paths, and public model responses omit artifact paths and internal creator IDs.

Artifacts must already exist locally. DistilBERT and LoRA inference use local-only loading; no model download is attempted.

## API authorization

All endpoints are under `/api/v1/organizations/{organization_id}/models` and use the existing organization membership dependency with the `ADMIN` role. Customers and ordinary agents are denied by the backend, regardless of frontend navigation visibility.

- `POST /` — register a model version.
- `GET /` — list registered versions.
- `GET /{model_id}` — retrieve version details.
- `POST /{model_id}/activate` — validate artifacts and activate.
- `POST /{model_id}/deactivate` — deactivate.

The model registry is application-wide, while authorization is granted through an active organization-admin membership. Activation/deactivation audit records are associated with the organization through which the administrator performed the action.

## Activation, transaction safety, and cache behavior

Activation validates the candidate artifacts before touching the previous active version. The previous active row is deactivated and flushed before the new row is activated, all inside one database transaction. If the transaction fails, it is rolled back, preserving the previously committed active version. The partial unique index is the final concurrency guard against two active versions for the same prediction task. Activation conflicts return HTTP 409.

Successful activation and deactivation write `MODEL_ACTIVATED` / `MODEL_DEACTIVATED` audit events and invalidate the local prediction cache for that task after commit.

The inference service reads the active model row from PostgreSQL for each triage request. Model weights are not loaded on every request: the in-memory cache reuses the loaded bundle for the same prediction task, model name, and version, and replaces it when the database reports a different version. Deactivation or a missing/invalid model returns HTTP 503. A cache invalidation message is process-local; other workers still detect version changes because each request resolves the active database row before consulting its cache.

## Frontend workflow

- Organization admins use **Models** to register local model versions, inspect task/status/creation date, activate (with confirmation), and deactivate versions.
- Agents and admins can run **AI Triage** from a ticket detail page.
- The result shows predicted intent, confidence, top candidate labels, suggested department, and model version.
- Loading, unavailable-model, and general failure states are shown.
- The result is explicitly advisory. It never changes ticket status, priority, or department automatically.

## Current limitations

- Only intent triage is currently wired into the ticket workflow; urgency and sentiment are not predicted.
- Department suggestions are heuristic mappings from predicted intent, not independently trained department predictions.
- Banking77 and Bitext intent labels have dataset/domain limitations; model quality has not yet been established on SupportIQ's own production tickets.
- Model artifacts must be placed on the server's local filesystem before registration and activation.
- No training, evaluation, model download, runtime smoke test, or migration execution is part of this phase.
