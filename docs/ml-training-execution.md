# SupportIQ Controlled Training Execution Guide (Phase 13)

## 1. Prerequisites

- Python virtual environment activated in `backend/` with `requirements.txt` installed.
- Internet access on first run to download `PolyAI/banking77`, `bitext/Bitext-customer-support-llm-chatbot-training-dataset`, and `distilbert-base-uncased` into the local Hugging Face cache.
- Hardware target: 8 GB RAM, NVIDIA RTX 2050 (4 GB VRAM) or CPU fallback.

## 2. Recommended Commands (Run from `backend/`)

### Full 4-Model Benchmark Run
```bash
python -m ml.training.cli --run-id benchmark-v1 --architectures all --device auto
```

### Individual Architecture Runs
```bash
python -m ml.training.cli --run-id baseline-v1 --architectures baseline
python -m ml.training.cli --run-id transformer-v1 --architectures custom_transformer
python -m ml.training.cli --run-id distilbert-v1 --architectures distilbert
python -m ml.training.cli --run-id lora-v1 --architectures distilbert_lora
```

## 3. Expected Artifact Locations

All outputs are written to `ml/checkpoints/runs/<run_id>/`:
- `comparison_report.json` and `comparison_report.md`
- `dataset_report.json` and `orchestrator_config.json`
- `<architecture>/best_model.pt`, `config.json`, `history.json`, `label_encoder.json`, `test_metrics.json` (plus `vocab.json` for custom models, `tokenizer/` for DistilBERT, and `adapter/` + `classifier_head.pt` for LoRA).

## 4. Interpreting Completed vs. Failed Runs

- `status: "completed"`: Training, early stopping, and held-out test evaluation succeeded.
- `status: "failed"` (`error_type: "cuda_oom"` or other): That architecture failed without corrupting earlier completed architectures. Reduce `--batch-size-hf` or use `--device cpu` if needed.


## 5. Progress, Exit Codes, and Recovery

- The launcher prints the selected configuration, an architecture-start message, and a completion/failure message for each architecture.
- A run exits with code `0` only when every requested architecture completes. If one or more architectures fail, the launcher writes the comparison reports, prints the failed architecture names, and exits with code `1`.
- A failed architecture may leave partial files in its run directory. Never reuse or manually overwrite that run ID; run IDs are immutable.
- To retry only a failed architecture, start a new run with a new run ID and the same sources, label field, seed, maximum length, and relevant batch/epoch settings. For example:

```bash
python -m ml.training.cli --run-id benchmark-v1-distilbert-retry --architectures distilbert --sources banking77 bitext --label-field intent_label --seed 42 --max-length 128 --device auto
```

- Individual retry reports are separate from the original multi-model report. Compare them only when their data and model settings match.
- The run directory preserves completed architecture artifacts even if a later architecture fails. The launcher does not automatically resume a partially completed run.
