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
- Tensor/device utilities, vocabulary and label encoding, ticket datasets, embeddings, scaled dot-product attention, baseline classifier, training/evaluation helpers.

### Phase 6 — Custom Transformer
- Implemented a compact Transformer encoder classifier from scratch with input/config validation.

### Phase 7 — Training and evaluation pipeline
- Leakage-aware preprocessing, train-only vocabulary/label encoder fitting, early stopping, macro-F1 evaluation, and baseline-versus-Transformer comparison.

### Phase 8 — DistilBERT fine-tuning
- Implemented DistilBERT classifier fine-tuning and comparison using the shared prepared data splits.

### Phase 9 — LoRA / PEFT
- Implemented DistilBERT LoRA adapters and four-model comparison workflow.

### Phase 10 — Local inference and AI triage
- Local artifact loading, model registry, cached prediction service, and advisory ticket triage API.

### Phase 11 — Persistent model management and frontend triage
- PostgreSQL model version registry with unique version identity and one-active-model-per-task enforcement.
- Admin-only registration/list/detail/activation/deactivation APIs with artifact path restrictions and audit events.
- Database-backed active model resolution, in-memory model caching, and ticket detail AI triage UI.

## Next phases

### Phase 12 — Model training, evaluation, and selection
- Train supported models only after the local dataset/artifact setup is ready.
- Evaluate accuracy, precision, recall, macro-F1, per-class performance, inference latency, and model size.
- Measure inference latency on a fixed validation batch after restoring each model’s best checkpoint; keep held-out test data for final predictive metrics only.
- Compare baseline, custom Transformer, full DistilBERT, and LoRA on identical splits.
- Select an active model based on measured results, not assumptions.

### Later — Production data and expanded tasks
- Build a privacy-conscious process for collecting and annotating real SupportIQ tickets.
- Evaluate domain shift and calibration on held-out real tickets.
- Add urgency, sentiment, or department prediction only when reliable labeled data exists.
