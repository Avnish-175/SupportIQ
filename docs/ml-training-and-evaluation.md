# SupportIQ Training & Evaluation Pipeline (Phase 7)

## 1. Leakage-Free Dataset Preparation (`ml/datasets/pipeline.py`)

`prepare_ticket_datasets` loads the selected Banking77 and/or Bitext source, normalizes and deduplicates text, and creates deterministic stratified train/validation/test splits (70/15/15 by default). Vocabulary and label encoder are fitted on training records only; validation/test records use those fitted encoders.

When multiple sources are combined for intent classification, intent labels are namespaced by source (for example, `banking77::cash_withdrawal`) because the two datasets do not share a guaranteed common intent taxonomy. Department labels remain shared heuristic categories. Dataset preparation fails clearly when a usable split cannot be created.

## 2. Training & Early Stopping (`ml/training/run_training.py`)

- Uses `CrossEntropyLoss`, `AdamW`, gradient clipping, and automatic CUDA/CPU device selection.
- Evaluates validation macro F1 after each epoch and selects the best checkpoint using validation data only.
- Stops after the configured patience without improvement.
- Saves model checkpoint, vocabulary, label encoder, configuration, history, dataset report, and held-out test metrics.

## 3. Evaluation Metrics (`ml/evaluation/metrics.py`)

Computes accuracy, macro precision/recall/F1, weighted F1, per-class metrics, and confusion matrix. Metric inputs are validated so mismatched lengths or out-of-range class IDs cannot silently distort results. The test split is never used for model selection or early stopping.

## 4. Baseline Comparison

`compare_baseline_vs_transformer(config)` trains the Phase 5 baseline and Phase 6 custom Transformer on the same prepared splits. It writes `comparison_report.json`. Results must come from an actual run; this implementation does not imply either model performs better.

## 5. Label Integrity and Limitations

- `intent_label` is the primary supervised task.
- `department_label` is a heuristic mapping, not a ground-truth department annotation.
- Urgency and sentiment are not trained without genuine labels.
- Banking77 and Bitext have different domains and intent taxonomies; source namespacing prevents false label equivalence in combined intent training.
- No model performance claims should be made until training and evaluation have actually been run.

## 6. Reproducing a Training Run (Not Executed)

```python
from ml.training.run_training import TrainingRunConfig, compare_baseline_vs_transformer

config = TrainingRunConfig(
    sources=("banking77", "bitext"),
    batch_size=8,
    num_epochs=10,
    seed=42,
)
report = compare_baseline_vs_transformer(config)
```
