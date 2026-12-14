# SupportIQ ML Roadmap

## Hardware Constraints & Design Principles

- **Target Hardware**: 8 GB System RAM, NVIDIA RTX 2050 (4 GB VRAM).
- **Strategy**:
  - Use compact encoder/seq2seq backbones (e.g., DistilBERT, DeBERTa-v3-small, or MiniLM).
  - Apply **PEFT (LoRA)** to minimize trainable parameters and VRAM usage.
  - Enable `fp16` mixed precision on CUDA with automatic **CPU fallback** when CUDA is unavailable.
  - Use small micro-batches with gradient accumulation.

## Phases

### Phase 1 (Current): ML Package Foundation
- Define dataset loading interfaces (`BaseDatasetLoader`).
- Define preprocessing and tokenization placeholders.
- Define model interface (`BaseTicketModel`), training configuration (`TrainingConfig`), evaluation (`Evaluator`), and inference (`BasePredictor`).

### Phase 2: Data & Preprocessing Pipeline
- Implement ticket text cleaning, PII redaction, and label encoding.
- Build Hugging Face `Dataset` adapters for exported PostgreSQL ticket data.

### Phase 5: PyTorch Fundamentals & ML Infrastructure
- Tensor/device utilities (`ml/utils/tensors.py`), `Vocabulary` & `LabelEncoder` (`ml/preprocessing/vocab.py`).
- `TicketClassificationDataset` and padding `DataLoader` (`ml/datasets/ticket_dataset.py`).
- `TokenEmbeddingWithPosition`, from-scratch `scaled_dot_product_attention`, `BaselineAttentionClassifier`, and `train_one_epoch` / `evaluate_epoch` / checkpoint utilities.

### Phase 6: Custom Transformer Encoder & Training
- `MultiHeadSelfAttention`, `PositionWiseFeedForward`, `TransformerEncoderLayer`, `TransformerEncoder`, and `SupportIQTransformerClassifier`.

### Phase 7–9: Training, DistilBERT Fine-Tuning & LoRA PEFT
- Leakage-free `prepare_ticket_datasets`, macro-F1 early stopping, `SupportIQDistilBERTClassifier`, and `SupportIQDistilBERTLoRAClassifier`.

### Phase 10: Inference & AI Triage Integration
- Local artifact `ModelRegistry`, `PredictionService` (`torch.inference_mode()`), and `POST /api/v1/organizations/{organization_id}/tickets/{ticket_id}/ai-triage`.

### Phase 11: Persistent Model Management & Frontend AI Triage
- PostgreSQL `model_versions` table, admin-only model management API, cache invalidation, `ModelsPage`, and advisory AI Triage UI on `TicketDetailPage`.
- Implement fine-tuning loop for ticket classification (department, priority, intent).
- Log metrics (accuracy, macro-F1) and save LoRA adapters.

### Phase 4: Inference Integration
- Load active `model_versions` in the inference service layer.
- Expose async-safe prediction calls for ticket triage.
