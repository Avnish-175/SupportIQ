# SupportIQ ML Inference & AI Ticket Triage (Phase 10)

## 1. Local Artifact Requirements (`ml/inference/model_loader.py`)

`load_model_bundle` loads local artifacts only (`local_files_only=True` for Hugging Face tokenizers/models) and raises `ModelUnavailableError` if any required file is missing:
- **Baseline / Custom Transformer**: `best_model.pt`, `vocab.json`, `label_encoder.json`, `config.json`.
- **DistilBERT**: `best_model.pt`, `tokenizer/`, `label_encoder.json`, `config.json`.
- **DistilBERT + LoRA**: `adapter/`, `classifier_head.pt`, `tokenizer/`, `label_encoder.json`, `config.json`.

## 2. Model Registry & Caching (`ml/inference/model_registry.py`, `prediction_service.py`)

- `ModelRegistry` is thread-safe (`threading.RLock`), validates artifacts before activation, and enforces **at most one active model** per `label_field` (`intent_label`).
- `PredictionService` caches the loaded `LoadedModelBundle` in memory so models are not reloaded per request.

## 3. Prediction & FastAPI Endpoint

- **Endpoint**: `POST /api/v1/organizations/{organization_id}/tickets/{ticket_id}/ai-triage`
- **Authorization**: `require_agent` (`AGENT` or `ADMIN` in the ticket's organization).
- **Non-Blocking Execution**: Runs inference in a worker thread via `anyio.to_thread.run_sync`.
- **Advisory Only**: Returns `predicted_intent`, `confidence`, `top_k`, `suggested_department` (heuristic mapping), `model_name`, `model_version`, and `predicted_at`. Never modifies ticket fields or fabricates urgency/sentiment.
- **Missing Model Behavior**: Returns HTTP `503` (`model_unavailable`) without exposing local filesystem paths.


## Static-review safeguards

- DistilBERT and LoRA inference explicitly set Transformers' `local_files_only=True` for both model configuration and base encoder loading. A local tokenizer alone does not guarantee the base weights are loaded without network access.
- Model activation validates the candidate artifacts before changing the currently active version. An active version cannot be overwritten in place.
- The prediction cache includes the prediction task (`label_field`) as part of its identity.
- Prediction requests reject invalid `top_k` values and non-string ticket text.
