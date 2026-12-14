from dataclasses import dataclass
import math

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer

from ml.models.transformer import SupportIQTransformerClassifier, TransformerConfig
from ml.utils.tensors import get_device


@dataclass(frozen=True)
class TransformerTrainingBundle:
    """Ready-to-train Transformer model, optimizer, criterion, and device."""

    model: SupportIQTransformerClassifier
    optimizer: Optimizer
    criterion: nn.Module
    device: torch.device


def build_transformer_training_bundle(
    config: TransformerConfig,
    *,
    device_preference: str = "auto",
    weight_decay: float = 0.01,
) -> TransformerTrainingBundle:
    """Instantiate the custom classifier, AdamW optimizer, and loss on the selected device."""
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be a finite non-negative value.")

    device = get_device(device_preference)
    model = SupportIQTransformerClassifier(config).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss().to(device)
    return TransformerTrainingBundle(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
    )
