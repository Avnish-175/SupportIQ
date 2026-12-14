from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from ml.evaluation.metrics import EpochMetrics
from ml.utils.tensors import get_device


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    *,
    max_grad_norm: float = 1.0,
) -> EpochMetrics:
    """Run one training epoch with gradient clipping."""
    model.to(device)
    criterion.to(device)
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)
        loss.backward()

        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        return EpochMetrics(loss=0.0, accuracy=0.0, total_samples=0)
    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=float(total_correct) / float(total_samples),
        total_samples=total_samples,
    )


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    criterion: nn.Module,
    device: torch.device,
) -> EpochMetrics:
    """Evaluate a model without gradient tracking."""
    model.to(device)
    criterion.to(device)
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_samples += batch_size

    if total_samples == 0:
        return EpochMetrics(loss=0.0, accuracy=0.0, total_samples=0)
    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=float(total_correct) / float(total_samples),
        total_samples=total_samples,
    )


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    epoch: int = 0,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Save model weights, optional optimizer state, and metadata."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "metadata": metadata or {},
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    torch.save(payload, target)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    device_preference: str = "auto",
) -> dict[str, Any]:
    """Load model weights (and optional optimizer state) onto the target device."""
    device = get_device(device_preference)
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint is missing the required model_state_dict.")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint
