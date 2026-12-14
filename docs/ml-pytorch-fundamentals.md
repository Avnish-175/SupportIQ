# SupportIQ PyTorch Fundamentals & ML Infrastructure (Phase 5)

## 1. Tensor Shapes & Conventions

- `B`: Batch size (small by default, e.g., `8` for 8 GB RAM / RTX 2050 4 GB VRAM).
- `L`: Sequence length (padded per batch via `collate_ticket_batch`).
- `d_model`: Embedding / hidden dimension (e.g., `128`).
- `C`: Number of target classes.

Standard batch dictionary from `create_ticket_dataloader`:
- `input_ids`: `torch.long` tensor of shape `(B, L)`
- `attention_mask`: `torch.long` tensor of shape `(B, L)` (`1` for real tokens, `0` for `<PAD>`)
- `labels`: `torch.long` tensor of shape `(B,)`

## 2. Vocabulary & Tokenization (`ml/preprocessing/vocab.py`)

- `Vocabulary` reserves `<PAD> = 0` and `<UNK> = 1`.
- Build only from training records (`Vocabulary.build_from_texts(train_texts)`) to prevent test leakage.
- `LabelEncoder` maps string labels (`intent_label` or `department_label`) to contiguous integer IDs. Both mapping classes validate unique, contiguous, non-negative indices when loaded or constructed.

## 3. Dataset & DataLoader (`ml/datasets/ticket_dataset.py`)

`TicketClassificationDataset` wraps `list[UnifiedTicketRecord]`, validates the requested target field, and filters out records where that target is `None` (never fabricating missing `urgency_label` or `sentiment_label`). Empty datasets are rejected when constructing a DataLoader, rather than failing later inside PyTorch's random sampler. The collate function is a top-level function partially applied with the padding ID, so it remains picklable with Windows multiprocessing workers.

```python
from ml.datasets import TicketClassificationDataset, create_ticket_dataloader
from ml.preprocessing import LabelEncoder, Vocabulary

vocab = Vocabulary.build_from_texts(r.ticket_text for r in train_records)
encoder = LabelEncoder.fit(r.intent_label for r in train_records if r.intent_label)
train_ds = TicketClassificationDataset(train_records, vocab, encoder, max_length=128)
train_loader = create_ticket_dataloader(train_ds, batch_size=8, shuffle=True)
```

## 4. Embeddings & Positional Encoding (`ml/models/embeddings.py`)

- `TokenEmbeddingWithPosition` embeds `(B, L)` -> `(B, L, d_model)`, scales by `sqrt(d_model)`, and adds fixed sinusoidal positional encodings (`SinusoidalPositionalEncoding`) with dropout.

## 5. Scaled Dot-Product Attention (`ml/models/attention.py`)

Implemented from scratch:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V$$

- Padded positions (`mask == 0`) are filled with `torch.finfo(scores.dtype).min / 2.0` before softmax for numerical stability.
- Fully masked rows are detected via `mask_bool.all(dim=-1, keepdim=True)` and zeroed after softmax to prevent `NaN` propagation.

## 6. Foundational Classifier & Training (`ml/models/classifier.py`, `ml/training/trainer.py`)

- `BaselineAttentionClassifier` combines `TokenEmbeddingWithPosition`, single-head `ScaledDotProductAttention`, residual `LayerNorm`, masked mean pooling, `Dropout`, and a linear classification head.
- `train_one_epoch` and `evaluate_epoch` move both the model and criterion to the requested device, transfer batches non-blockingly, apply gradient clipping (`max_grad_norm=1.0`), and use `torch.no_grad()` for evaluation. Checkpoint persistence is provided by `save_checkpoint` and `load_checkpoint`; loading uses `weights_only=True` and maps tensors to the selected device.

## 7. Preparing for Phase 6 (Custom Transformer)

Phase 6 will extend these exact building blocks (`TokenEmbeddingWithPosition`, `scaled_dot_product_attention`, `attention_mask` conventions, and `trainer.py`) into multi-head self-attention, feed-forward blocks, and stacked Transformer encoder layers.
