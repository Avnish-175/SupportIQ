# SupportIQ ML Roadmap

## Hardware Constraints & Design Principles

- **Target hardware:** 8 GB system RAM and NVIDIA RTX 2050 (4 GB VRAM).
- Prefer compact models, small batches, short sequences, gradient accumulation, and CPU fallback.
- Use local artifacts for inference; do not download model weights at prediction time.

## Completed phases

### Phase 4 — Dataset engineering
- Unified Banking77 and Bitext customer-support datasets, normalized labels, cleaned/deduplicated text, and stratified train/validation/test splits.
- Intent labels are source-namespaced when combining datasets; department mapping is heuristic.

### Phase 5 — PyTorch infrastructure
- Tensor/device utilities, vocabulary and label encoding, ticket datasets, embeddings, scaled dot-product attention, baseline classifier, and training/evaluation helpers.

### Phase 6 — Custom Transformer
- Implemented a compact Transformer encoder classifier from scratch with input/config validation.

### Phase 7 — Training and evaluation pipeline
- Leakage-aware preprocessing, train-only vocabulary/label encoder fitting, early stopping, macro-F1 evaluation, and baseline-versus-Transformer comparison.

### Phase 8 — DistilBERT fine-tuning
- Implemented DistilBERT classifier fine-tuning and comparison using shared prepared data splits.

### Phase 9 — LoRA / PEFT
- Implemented DistilBERT LoRA adapters and four-model comparison workflow.

### Phase 10 — Local inference and AI triage
- Local artifact loading, model registry, cached prediction service, and advisory ticket triage API.

### Phase 11 — Persistent model management and frontend triage
- PostgreSQL model version registry with unique version identity and one-active-model-per-task enforcement.
- Admin-only registration/list/detail/activation/deactivation APIs with artifact path restrictions and audit events.
- Database-backed active model resolution, in-memory model caching, and ticket detail AI triage UI.

### Phase 12 — Controlled training, evaluation, and model selection
- Trained and compared baseline, custom Transformer, DistilBERT, and DistilBERT-LoRA on shared data splits.
- Selected models using validation Macro F1; held-out test metrics were reserved for final reporting.
- Added model size, parameter counts, training duration, and forward-pass inference latency measurements.

### Phase 13 — Training execution and benchmark preparation
- Added a CLI for controlled sequential architecture runs, progress reporting, failure isolation, and recovery guidance.
- Added visible epoch/batch progress logging so long-running training stages provide feedback.

### Phase 14 — Production model registration and AI triage integration
- Registered benchmark-v2 DistilBERT as the recommended intent model and the baseline architecture as a lightweight fallback.
- Hardened idempotent registration so an existing model/version is accepted only when architecture, label field, and resolved artifact directory match.
- Kept activation as an explicit administrator action; AI triage uses the active database-registered model and remains advisory.

### Phase 15 — Final integration and project closeout
- Reviewed the ticket detail AI triage flow and updated the project README with architecture, setup guidance, benchmark results, model activation workflow, and limitations.
- Project is prepared for demonstration and resume presentation, subject to local environment setup and runtime verification.

## Future improvements (not part of the completed scope)

- Build a privacy-conscious process for collecting and annotating real SupportIQ tickets.
- Evaluate domain shift, calibration, and model quality on held-out real SupportIQ tickets.
- Add urgency, sentiment, or independently trained department prediction only when reliable ground-truth labels are available.
- Complete deployment hardening, monitoring, backups, and operational validation before production use.

## Verification boundary

The benchmark training run was completed by the project owner and its reported metrics are documented in the README. Repository reviews in this project were static inspections unless explicitly stated otherwise. Database migrations, fresh-environment installation, automated tests, production builds, and full end-to-end deployment have not been independently executed as part of project closeout.
