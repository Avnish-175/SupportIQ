from dataclasses import dataclass
import time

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
    if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
        raise ValueError("logits must be (batch, classes) and labels must be (batch,).")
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
    if type(num_classes) is not int or num_classes < 1:
        raise ValueError("num_classes must be a positive integer.")
    if len(preds) != len(targets):
        raise ValueError("preds and targets must contain the same number of items.")
    if any(type(value) is not int or not 0 <= value < num_classes for value in preds):
        raise ValueError("Every prediction must be an integer in [0, num_classes).")
    if any(type(value) is not int or not 0 <= value < num_classes for value in targets):
        raise ValueError("Every target must be an integer in [0, num_classes).")
    if label_names is not None and len(label_names) != num_classes:
        raise ValueError("label_names length must equal num_classes.")

    matrix = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for target, prediction in zip(targets, preds):
        matrix[target][prediction] += 1

    total = len(targets)
    correct = sum(matrix[index][index] for index in range(num_classes))
    accuracy = float(correct) / float(total) if total else 0.0

    per_class: dict[str, dict[str, float]] = {}
    precisions: list[float] = []
    recalls: list[float] = []
    f1_scores: list[float] = []
    supports: list[int] = []

    for class_index in range(num_classes):
        true_positive = matrix[class_index][class_index]
        false_positive = sum(
            matrix[row][class_index]
            for row in range(num_classes) if row != class_index
        )
        false_negative = sum(
            matrix[class_index][column]
            for column in range(num_classes) if column != class_index
        )
        support = true_positive + false_negative
        precision = (
            float(true_positive) / float(true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )
        recall = (
            float(true_positive) / float(true_positive + false_negative)
            if true_positive + false_negative else 0.0
        )
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        name = label_names[class_index] if label_names is not None else str(class_index)
        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": float(support),
        }
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)
        supports.append(support)

    macro_precision = sum(precisions) / num_classes
    macro_recall = sum(recalls) / num_classes
    macro_f1 = sum(f1_scores) / num_classes
    weighted_f1 = (
        sum(score * support for score, support in zip(f1_scores, supports)) / total
        if total else 0.0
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
    model.to(device)
    model.eval()
    all_preds: list[int] = []
    all_targets: list[int] = []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask)
        predictions = logits.argmax(dim=-1)
        all_preds.extend(predictions.cpu().tolist())
        all_targets.extend(labels.cpu().tolist())

    return compute_classification_metrics(
        preds=all_preds,
        targets=all_targets,
        num_classes=num_classes,
        label_names=label_names,
    )


@torch.inference_mode()
def measure_inference_latency(
    model: nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    device: torch.device,
    *,
    warmup_iterations: int = 5,
    measurement_iterations: int = 30,
    max_batch_size: int = 4,
) -> dict[str, float | int | str]:
    """Measure model-forward latency on one fixed validation batch."""
    if type(warmup_iterations) is not int or warmup_iterations < 0:
        raise ValueError("warmup_iterations must be a non-negative integer.")
    if type(measurement_iterations) is not int or measurement_iterations < 1:
        raise ValueError("measurement_iterations must be a positive integer.")
    if type(max_batch_size) is not int or max_batch_size < 1:
        raise ValueError("max_batch_size must be a positive integer.")
    try:
        batch = next(iter(dataloader))
    except StopIteration as exc:
        raise ValueError("Cannot measure latency on an empty dataloader.") from exc

    input_ids = batch["input_ids"][:max_batch_size].to(device)
    attention_mask = batch["attention_mask"][:max_batch_size].to(device)
    batch_size = int(input_ids.size(0))
    if batch_size < 1:
        raise ValueError("Latency measurement batch must contain at least one sample.")

    model = model.to(device)
    model.eval()
    for _ in range(warmup_iterations):
        model(input_ids=input_ids, attention_mask=attention_mask)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for _ in range(measurement_iterations):
        model(input_ids=input_ids, attention_mask=attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    total_samples = batch_size * measurement_iterations
    return {
        "batch_size": batch_size,
        "max_batch_size": max_batch_size,
        "warmup_iterations": warmup_iterations,
        "measurement_iterations": measurement_iterations,
        "total_samples": total_samples,
        "total_duration_seconds": elapsed,
        "milliseconds_per_batch": elapsed * 1000.0 / measurement_iterations,
        "milliseconds_per_sample": elapsed * 1000.0 / total_samples,
        "device": str(device),
        "measurement_source": "validation_batch",
    }
