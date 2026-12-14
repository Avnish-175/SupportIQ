# SupportIQ Controlled Model Training, Evaluation & Selection (Phase 12)

## 1. Training Orchestration (`ml/training/orchestrator.py`)

`run_controlled_training(OrchestratedRunConfig(run_id=...))` runs `baseline`, `custom_transformer`, `distilbert`, and `distilbert_lora` on identical `PreparedDataPipeline` splits (`seed=42`, train-only vocabulary and label encoder).
- **Non-Overwriting**: Refuses to overwrite an existing `ml/checkpoints/runs/<run_id>/` directory.
- **Failure Isolation**: Failed/incomplete runs are recorded with `status: "failed"` and never marked successful.
- **Hardware Defaults**: `batch_size_custom=8`, `batch_size_hf=4`, `gradient_accumulation_steps=2`, `max_length=128` for 8 GB RAM / RTX 2050.

## 2. Evaluation & Comparison Reports

Each completed run records:
- `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `per_class`, `confusion_matrix`.
- `duration_seconds`, `storage_size_bytes`, and `parameter_stats`.
- Outputs both `comparison_report.json` and `comparison_report.md`, distinguishing `unavailable` (`None`) from `0.0`.

## 3. Model Selection (`ml/evaluation/selection.py`)

`select_best_model(comparison_report)`:
- Filters to `status == "completed"` runs.
- Selects the best model primarily by **macro F1**, with `storage_size_bytes` and `duration_seconds` as secondary tie-breakers.
- Returns a `registration_payload` eligible for the Phase 11 admin API without automatically activating any model.
