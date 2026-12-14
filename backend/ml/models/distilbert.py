from dataclasses import dataclass

import torch
import torch.nn as nn
import math
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True)
class DistilBERTConfig:
    """Configuration for SupportIQDistilBERTClassifier (8 GB RAM / RTX 2050 defaults)."""

    num_classes: int
    pretrained_model_name: str = "distilbert-base-uncased"
    max_length: int = 128
    dropout: float = 0.2
    local_files_only: bool = False


class SupportIQDistilBERTClassifier(nn.Module):
    """Lightweight DistilBERT sequence classifier for SupportIQ intent classification."""

    def __init__(self, config: DistilBERTConfig) -> None:
        super().__init__()
        if type(config.num_classes) is not int or config.num_classes < 2:
            raise ValueError("num_classes must be an integer >= 2.")
        if not isinstance(config.pretrained_model_name, str) or not config.pretrained_model_name.strip():
            raise ValueError("pretrained_model_name must be a non-empty string.")
        if type(config.max_length) is not int or config.max_length < 1:
            raise ValueError("max_length must be a positive integer.")
        if not math.isfinite(config.dropout) or not 0.0 <= config.dropout < 1.0:
            raise ValueError("dropout must be finite and in [0, 1).")

        self.config = config
        hf_config = AutoConfig.from_pretrained(config.pretrained_model_name, local_files_only=config.local_files_only)
        self.encoder = AutoModel.from_pretrained(
            config.pretrained_model_name, config=hf_config, local_files_only=config.local_files_only
        )
        hidden_size = int(hf_config.hidden_size)
        self.dropout = nn.Dropout(p=config.dropout)
        self.classifier = nn.Linear(hidden_size, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return classification logits of shape (B, num_classes)."""
        if input_ids.ndim != 2 or input_ids.size(0) == 0 or input_ids.size(1) == 0:
            raise ValueError("input_ids must have non-empty shape (batch, sequence_length).")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must contain integer token IDs.")
        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask must have the same shape as input_ids.")
            if attention_mask.device != input_ids.device:
                raise ValueError("attention_mask and input_ids must be on the same device.")
            if not torch.all((attention_mask == 0) | (attention_mask == 1)):
                raise ValueError("attention_mask must contain only 0 and 1.")
        if input_ids.size(1) > self.config.max_length:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds max_length {self.config.max_length}."
            )

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # DistilBERT uses the [CLS] token representation at index 0
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_output))
