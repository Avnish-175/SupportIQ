from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoConfig, AutoModel


@dataclass(frozen=True)
class DistilBERTLoRAConfig:
    """Configuration for LoRA-adapted DistilBERT (8 GB RAM / RTX 2050 defaults)."""

    num_classes: int
    pretrained_model_name: str = "distilbert-base-uncased"
    max_length: int = 128
    dropout: float = 0.2
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    bias: str = "none"
    target_modules: tuple[str, ...] = ("q_lin", "k_lin", "v_lin", "out_lin")


class SupportIQDistilBERTLoRAClassifier(nn.Module):
    """Parameter-efficient LoRA DistilBERT classifier for SupportIQ."""

    def __init__(self, config: DistilBERTLoRAConfig) -> None:
        super().__init__()
        if config.num_classes < 2:
            raise ValueError("num_classes must be >= 2.")
        if config.r < 1:
            raise ValueError("LoRA rank r must be >= 1.")
        if not config.target_modules:
            raise ValueError("target_modules must be non-empty.")

        self.config = config
        hf_config = AutoConfig.from_pretrained(config.pretrained_model_name)
        base_encoder = AutoModel.from_pretrained(
            config.pretrained_model_name, config=hf_config
        )

        lora_cfg = LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            r=config.r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias=config.bias,
            target_modules=list(config.target_modules),
        )
        self.encoder = get_peft_model(base_encoder, lora_cfg)

        hidden_size = int(hf_config.hidden_size)
        self.dropout = nn.Dropout(p=config.dropout)
        self.classifier = nn.Linear(hidden_size, config.num_classes)
        for param in self.classifier.parameters():
            param.requires_grad = True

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
        cls_output = outputs.last_hidden_state[:, 0, :]
        return self.classifier(self.dropout(cls_output))

    def parameter_stats(self) -> dict[str, float | int]:
        """Return trainable and total parameter counts."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = (100.0 * float(trainable) / float(total)) if total > 0 else 0.0
        return {
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_percentage": pct,
        }

    def save_adapter(self, output_dir: str | Path) -> None:
        """Save LoRA adapter weights and classification head separately."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(target / "adapter")
        torch.save(self.classifier.state_dict(), target / "classifier_head.pt")

    @classmethod
    def load_adapter(
        cls,
        output_dir: str | Path,
        config: DistilBERTLoRAConfig,
        device: torch.device | str = "cpu",
    ) -> "SupportIQDistilBERTLoRAClassifier":
        """Load a saved LoRA adapter and classification head onto base DistilBERT."""
        target = Path(output_dir)
        instance = cls.__new__(cls)
        nn.Module.__init__(instance)
        instance.config = config

        hf_config = AutoConfig.from_pretrained(config.pretrained_model_name)
        base_encoder = AutoModel.from_pretrained(
            config.pretrained_model_name, config=hf_config
        )
        instance.encoder = PeftModel.from_pretrained(base_encoder, target / "adapter")
        hidden_size = int(hf_config.hidden_size)
        instance.dropout = nn.Dropout(p=config.dropout)
        instance.classifier = nn.Linear(hidden_size, config.num_classes)
        instance.classifier.load_state_dict(
            torch.load(target / "classifier_head.pt", map_location=device, weights_only=True)
        )
        return instance.to(device)
