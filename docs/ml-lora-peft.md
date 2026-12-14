# SupportIQ LoRA / Parameter-Efficient Fine-Tuning (Phase 9)

## 1. What Is LoRA?

Low-Rank Adaptation (LoRA) freezes the pretrained transformer weights $W_0 \in \mathbb{R}^{d \times k}$ and injects trainable low-rank decomposition matrices $B \in \mathbb{R}^{d \times r}$ and $A \in \mathbb{R}^{r \times k}$ ($r \ll \min(d, k)$):

$$W = W_0 + \frac{\alpha}{r} B A$$

## 2. DistilBERT Target Modules (`ml/models/distilbert_lora.py`)

`SupportIQDistilBERTLoRAClassifier` applies `peft.LoraConfig` (`TaskType.FEATURE_EXTRACTION`) to DistilBERT's attention projections:
- `q_lin`, `k_lin`, `v_lin`, `out_lin`
- Defaults: `r = 8`, `lora_alpha = 16`, `lora_dropout = 0.1`, `bias = "none"`.

## 3. Frozen vs. Trainable Parameters

- **Frozen**: All original `distilbert-base-uncased` encoder weights.
- **Trainable**: Injected LoRA adapter matrices (`A`, `B`) + `self.classifier` linear head.
- `model.parameter_stats()` reports `trainable_parameters`, `total_parameters`, and `trainable_percentage`.

## 4. Adapter Saving & Loading

- `model.save_adapter(output_dir)` saves LoRA adapter weights to `adapter/` and the classification head to `classifier_head.pt`.
- `SupportIQDistilBERTLoRAClassifier.load_adapter(output_dir, config)` reconstructs the base model with the saved adapter and head for inference.

## 5. Full Fine-Tuning vs. LoRA & Hardware Considerations

- LoRA substantially reduces trainable parameters and optimizer state memory during training on 8 GB RAM / RTX 2050 (4 GB VRAM).
- Note: LoRA does **not** guarantee lower total inference memory unless adapters are merged into the base weights, as the base model still resides in memory.
