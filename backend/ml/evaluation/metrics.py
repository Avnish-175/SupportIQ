from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EpochMetrics:
    """Loss and accuracy summary for a training or evaluation epoch."""

    loss: float
    accuracy: float
    total_samples: int


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 classification accuracy from logits (B, C) and labels (B,)."""
    if labels.numel() == 0:
        return 0.0
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    return float(correct) / float(labels.numel())
