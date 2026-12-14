# SupportIQ Custom Transformer Encoder (Phase 6)

## 1. Architecture Overview

`SupportIQTransformerClassifier` (`backend/ml/models/transformer.py`) is built from scratch on top of Phase 5 components:
- **Input**: `input_ids` `(B, L)` and `attention_mask` `(B, L)`.
- **Embeddings**: Reuses `TokenEmbeddingWithPosition` (`nn.Embedding` scaled by `sqrt(d_model)` + `SinusoidalPositionalEncoding` + `Dropout`).
- **Encoder Stack**: `TransformerEncoder` with `num_layers` `TransformerEncoderLayer` blocks.
- **Pooling & Head**: Masked mean pooling over non-padding tokens `(B, d_model)` -> `Dropout` -> `Linear(d_model, num_classes)` -> logits `(B, C)`.

## 2. Multi-Head Self-Attention (`MultiHeadSelfAttention`)

1. Linear projections map `(B, L, d_model)` to `Q`, `K`, `V`.
2. Split into `num_heads` heads: `(B, H, L, d_k)` where `d_k = d_model // num_heads`.
3. Reuse Phase 5 `scaled_dot_product_attention` with `mask.unsqueeze(1)` `(B, 1, L)`.
4. Concatenate heads back to `(B, L, d_model)` and apply `out_proj`.

## 3. Position-Wise Feed-Forward & Residual Normalization

- `PositionWiseFeedForward`: `Linear(d_model, d_ff)` -> `GELU` -> `Dropout` -> `Linear(d_ff, d_model)`.
- `TransformerEncoderLayer`: Uses consistent **Post-LN** residual normalization:
  - `x = norm1(x + dropout1(self_attn(x, mask)))`
  - `x = norm2(x + dropout2(ffn(x)))`

## 4. Hardware-Conscious Defaults (8 GB RAM / RTX 2050 4 GB VRAM)

`TransformerConfig` defaults:
- `d_model = 128`, `num_heads = 4`, `num_layers = 2`, `d_ff = 256`
- `max_len = 128`, `dropout = 0.1`, `learning_rate = 3e-4`
- Recommended batch size: `4–8` via `create_ticket_dataloader`.

## 5. Supervised Task & Label Policy

- **Primary Task**: `intent_label` classification.
- **Department Classification**: Supported via derived `department_label`, which is a **heuristic mapping** from intent labels.
- **Urgency / Sentiment**: Not trained in Phase 6 because no genuine ground-truth labels exist in the current datasets.

## 6. Training Integration

Use `build_transformer_training_bundle(config)` (`backend/ml/training/transformer_setup.py`) with Phase 5's `train_one_epoch`, `evaluate_epoch`, `save_checkpoint`, and `load_checkpoint` (`backend/ml/training/trainer.py`). `BaselineAttentionClassifier` remains intact for future benchmarking.
