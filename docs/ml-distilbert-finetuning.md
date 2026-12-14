# SupportIQ DistilBERT Fine-Tuning & Evaluation (Phase 8)

## Architecture
`SupportIQDistilBERTClassifier` wraps a configurable Hugging Face encoder, takes the first-token hidden representation, and applies dropout plus a linear classification head. Configuration and input tensor shapes, dtypes, masks, and sequence limits are validated.

## Tokenization and Splits
The pipeline uses the Phase 7 `DatasetSplits` and training-fitted `LabelEncoder`, Hugging Face tokenization, and dynamic batch padding. Train, validation, and test loaders must all contain usable labeled records.

## Fine-Tuning
Defaults are conservative for an 8 GB RAM / RTX 2050 system: batch size 4, gradient accumulation 2, sequence length 128, learning rate 2e-5, and five epochs. CUDA mixed precision is optional and disabled automatically on CPU. Incomplete gradient-accumulation windows are normalized by their actual number of micro-batches.

Validation macro F1 selects the checkpoint and controls early stopping. Test data is evaluated only after the best checkpoint is restored. No training results are claimed until an actual run is performed.

## Three-Model Comparison
`compare_all_models` creates one prepared split/label mapping and shares it across the baseline, custom Transformer, and DistilBERT. It rejects mismatched source, label-field, seed, or sequence-length settings rather than reporting a misleading comparison.

## Artifacts
Saved under `ml/checkpoints/distilbert/`: best checkpoint, tokenizer, label encoder, configuration, training history, test metrics, and comparison report.

## Limitations
- Pretrained model and dataset downloads are required when the pipeline is eventually executed.
- This phase has only been statically inspected; no training, downloads, tests, builds, or runtime verification were performed.
- Department labels remain heuristic when used as the target.
