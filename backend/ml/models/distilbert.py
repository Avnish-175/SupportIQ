from dataclasses import dataclass

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True)
class DistilBERTConfig:
    """Configuration for SupportIQDistilBERTClassifier (8 GB RAM / RTX 2050 defaults)."""

    num_classes: int
    pretrained_model_name: str = "distilbert-base-uncased"
    max_length: int = 128
    dropout: float = 0.2


class SupportIQDistilBERTClassifier(nn.Module):
    """Lightweight DistilBERT sequence classifier for SupportIQ intent classification."""

    def __init__(self, config: DistilBERTConfig) -> None:
        super().__init__()
        if config.num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        if config.max_length < 1:
            raise ValueError("max_length must be >= 1.")

        self.config = config
        hf_config = AutoConfig.from_pretrained(config.pretrained_model_name)
        self.encoder = AutoModel.from_pretrained(
            config.pretrained_model_name, config=hf_config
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
        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be 2D (B, L), got shape {tuple(input_ids.shape)}."
            )
        if input_ids.size(1) > self.config.max_length:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} exceeds max_length {self.config.max_length}."
            )

        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # DistilBERT uses the [CLS] token representation at index 0
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_output))
