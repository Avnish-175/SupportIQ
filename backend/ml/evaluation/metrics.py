from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@dataclass(frozen=True)
class EpochMetrics:
    """Loss and accuracy summary for a training or evaluation epoch."""

    loss: float
    accuracy: float
    total_samples: int


@dataclass(frozen=True)
class ClassificationMetrics:
    """Detailed multi-class classification metrics."""

    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    per_class: dict[str, dict[str, float]]
    confusion_matrix: list[list[int]]
    total_samples: int


def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute top-1 classification accuracy from logits (B, C) and labels (B,)."""
    if labels.numel() == 0:
        return 0.0
    preds = logits.argmax(dim=-1)
    correct = (preds == labels).sum().item()
    return float(correct) / float(labels.numel())


def compute_classification_metrics(
    preds: list[int],
    targets: list[int],
    num_classes: int,
    label_names: list[str] | None = None,
) -> ClassificationMetrics:
    """Compute accuracy, precision, recall, macro/weighted F1, and confusion matrix."""
    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(targets, preds):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            matrix[t][p] += 1

    total = len(targets)
    correct = sum(matrix[i][i] for i in range(num_classes))
    accuracy = float(correct) / float(total) if total > 0 else 0.0

    per_class: dict[str, dict[str, float]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for c in range(num_classes):
        tp = matrix[c][c]
        fp = sum(matrix[r][c] for r in range(num_classes) if r != c)
        fn = sum(matrix[c][col] for col in range(num_classes) if col != c)
        support = tp + fn

        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        name = label_names[c] if label_names and c < len(label_names) else str(c)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(support),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    macro_precision = sum(precisions) / float(num_classes) if num_classes > 0 else 0.0
    macro_recall = sum(recalls) / float(num_classes) if num_classes > 0 else 0.0
    macro_f1 = sum(f1s) / float(num_classes) if num_classes > 0 else 0.0
    weighted_f1 = (
        sum(f * s for f, s in zip(f1s, supports)) / float(total) if total > 0 else 0.0
    )

    return ClassificationMetrics(
        accuracy=accuracy,
        macro_precision=macro_precision,
        macro_recall=macro_recall,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class=per_class,
        confusion_matrix=matrix,
        total_samples=total,
    )


@torch.no_grad()
def evaluate_model_metrics(
    model: nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    num_classes: int,
    label_names: list[str] | None = None,
) -> ClassificationMetrics:
    """Run inference on a DataLoader and compute full classification metrics."""
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    return compute_classification_metrics(
        preds=all_preds,
        targets=all_targets,
        num_classes=num_classes,
        label_names=label_names,
    )
