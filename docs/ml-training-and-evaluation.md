# SupportIQ Training & Evaluation Pipeline (Phase 7)

## 1. Leakage-Free Dataset Preparation (`ml/datasets/pipeline.py`)

`prepare_ticket_datasets` orchestrates:
1. Loading Banking77 and/or Bitext datasets via Phase 4 loaders.
2. Normalizing and deduplicating records (`clean_and_deduplicate`) **before** splitting.
3. Creating deterministic stratified splits (`70%` train, `15%` validation, `15%` test, `seed=42`).
4. Building `Vocabulary` and fitting `LabelEncoder` **strictly on `splits.train`** only.
5. Filtering validation/test records to known training labels and building `DataLoader`s.

## 2. Training & Early Stopping (`ml/training/run_training.py`)

`train_model_with_early_stopping`:
- Uses `CrossEntropyLoss`, `AdamW`, gradient clipping (`max_grad_norm=1.0`), and `get_device("auto")` (CUDA with CPU fallback).
- Evaluates validation **macro F1** after each epoch.
- Saves the best checkpoint (`best_model.pt`) when validation macro F1 improves.
- Stops early after `patience` epochs without improvement.
- Persists `vocab.json`, `label_encoder.json`, `config.json`, `history.json`, and `test_metrics.json`.

## 3. Evaluation Metrics (`ml/evaluation/metrics.py`)

`compute_classification_metrics` and `evaluate_model_metrics` compute:
- Accuracy, Macro Precision, Macro Recall, **Macro F1** (primary model-selection metric), Weighted F1, per-class Precision/Recall/F1, and Confusion Matrix.
- Test data is **never** used for model selection or early stopping.

## 4. Baseline Comparison & Dataset-Specific Evaluation

`compare_baseline_vs_transformer(config)` trains and evaluates both `BaselineAttentionClassifier` and `SupportIQTransformerClassifier` on the exact same splits and writes `comparison_report.json`.

- **Dataset-specific runs**: Pass `sources=("banking77",)`, `sources=("bitext",)`, or `sources=("banking77", "bitext")`. Note that dataset-specific comparisons are affected by domain and label-distribution differences.
- **Label integrity**: `intent_label` is the primary supervised task; `department_label` is a heuristic mapping; urgency and sentiment are not trained without genuine ground-truth labels.

## 5. Reproducing a Training Run (Not Executed)

```python
from ml.training.run_training import TrainingRunConfig, compare_baseline_vs_transformer

config = TrainingRunConfig(sources=("banking77", "bitext"), batch_size=8, num_epochs=10, seed=42)
report = compare_baseline_vs_transformer(config)
```
