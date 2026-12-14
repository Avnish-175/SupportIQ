# SupportIQ Controlled Model Training, Evaluation & Selection (Phase 12)

## 1. Training Orchestration (`ml/training/orchestrator.py`)

`run_controlled_training(OrchestratedRunConfig(run_id=...))` runs `baseline`, `custom_transformer`, `distilbert`, and `distilbert_lora` on identical `PreparedDataPipeline` splits (`seed=42`, train-only vocabulary and label encoder).
- **Non-Overwriting**: Refuses to overwrite an existing `ml/checkpoints/runs/<run_id>/` directory.
- **Failure Isolation**: Failed/incomplete runs are recorded with `status: "failed"` and never marked successful.
- **Hardware Defaults**: `batch_size_custom=8`, `batch_size_hf=4`, `gradient_accumulation_steps=2`, `max_length=128` for 8 GB RAM / RTX 2050.

## 2. Evaluation & Comparison Reports

Each completed run records:
- `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`, `per_class`, `confusion_matrix`.
- `duration_seconds`, `storage_size_bytes`, `parameter_stats`, and `inference_latency` (milliseconds per sample and per batch).
- Outputs both `comparison_report.json` and `comparison_report.md`, distinguishing `unavailable` (`None`) from `0.0`.

## 3. Model Selection (`ml/evaluation/selection.py`)

`select_best_model(comparison_report)`:
- Filters to completed runs with valid validation and held-out test metrics.
- Selects primarily by **validation macro F1**. Held-out test metrics are reported separately and never used to choose the winner, preventing test-set leakage.
- Uses artifact size and training duration only as secondary tie-breakers.
- Returns a `registration_payload` eligible for the Phase 11 admin API without automatically activating any model.


## 4. Evaluation Integrity

Validation macro F1 is used for early stopping and cross-architecture model selection. The held-out test split is evaluated only after checkpoint selection and is used for final reporting, not for choosing the winning architecture. Parameter counts include both trainable and total parameters for every supported architecture.


## 5. Inference Latency Measurement

Inference latency is measured on a fixed batch of up to four examples from the validation loader after restoring the best validation checkpoint. All architectures use the same maximum benchmark batch size. The measurement excludes dataset loading and input transfer, and times model forward execution only. It performs five warm-up iterations and thirty timed iterations by default, synchronizing CUDA before and after timing. Results include the actual batch size, device, total duration, milliseconds per batch, and milliseconds per sample. The held-out test set is not used for latency measurement or model selection.
