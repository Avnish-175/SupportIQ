# SupportIQ DistilBERT Fine-Tuning & Evaluation (Phase 8)

## 1. Architecture (`ml/models/distilbert.py`)

`SupportIQDistilBERTClassifier` wraps Hugging Face `AutoModel.from_pretrained("distilbert-base-uncased")`:
- Extracts the `[CLS]` token representation (`last_hidden_state[:, 0, :]`).
- Applies `Dropout` (`0.2` default) and a `Linear(hidden_size, num_classes)` classification head.
- Validates `num_classes >= 2`, `max_length >= 1`, and 2D `input_ids` within `max_length`.

## 2. Tokenization & Leakage-Free Splits (`ml/datasets/distilbert_dataset.py`)

- Uses `AutoTokenizer.from_pretrained(pretrained_model_name)` and `DataCollatorWithPadding` for dynamic batch padding.
- Reuses Phase 7's exact `DatasetSplits` and training-only `LabelEncoder`.

## 3. Fine-Tuning & Hardware Optimizations (`ml/training/distilbert_training.py`)

Tuned for 8 GB RAM and NVIDIA RTX 2050 (4 GB VRAM):
- `batch_size = 4`, `gradient_accumulation_steps = 2` (effective batch size 8).
- `max_length = 128`, `learning_rate = 2e-5`, `num_epochs = 5`, `patience = 2`.
- Optional `fp16` mixed precision via `torch.amp.autocast("cuda")` and `GradScaler` when CUDA is available, with automatic CPU fallback.
- Best checkpoint selected by validation **macro F1**; final evaluation run once on the held-out test split.

## 4. Artifact Management (`ml/checkpoints/distilbert/`)

Saved artifacts:
- `best_model.pt`
- `tokenizer/` (pretrained tokenizer files)
- `label_encoder.json`
- `config.json`
- `history.json`
- `test_metrics.json`
- `comparison_report.json` (3-way comparison: Baseline vs Custom Transformer vs DistilBERT)

## 5. Reproducibility (Not Executed)

```python
from ml.training.distilbert_training import compare_all_models

report = compare_all_models()
```
