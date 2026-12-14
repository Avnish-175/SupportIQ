import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW

from ml.datasets.pipeline import PreparedDataPipeline, prepare_ticket_datasets
from ml.evaluation.metrics import ClassificationMetrics, evaluate_model_metrics
from ml.models.classifier import BaselineAttentionClassifier
from ml.models.transformer import SupportIQTransformerClassifier, TransformerConfig
from ml.training.trainer import (
    load_checkpoint,
    save_checkpoint,
    train_one_epoch,
)
from ml.utils.tensors import get_device


@dataclass(frozen=True)
class TrainingRunConfig:
    """Configuration for a reproducible Phase 7 training & evaluation run."""

    sources: tuple[str, ...] = ("banking77", "bitext")
    label_field: str = "intent_label"
    batch_size: int = 8
    max_length: int = 128
    d_model: int = 128
    num_heads: int = 4
    num_layers: int = 2
    d_ff: int = 256
    dropout: float = 0.1
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 10
    patience: int = 3
    seed: int = 42
    device_preference: str = "auto"
    artifact_dir: str = "ml/checkpoints/transformer"


def set_seed(seed: int) -> None:
    """Set random seeds for Python and PyTorch reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metrics_to_dict(metrics: ClassificationMetrics) -> dict[str, Any]:
    return {
        "accuracy": metrics.accuracy,
        "macro_precision": metrics.macro_precision,
        "macro_recall": metrics.macro_recall,
        "macro_f1": metrics.macro_f1,
        "weighted_f1": metrics.weighted_f1,
        "total_samples": metrics.total_samples,
        "per_class": metrics.per_class,
        "confusion_matrix": metrics.confusion_matrix,
    }


def train_model_with_early_stopping(
    model: nn.Module,
    pipeline: PreparedDataPipeline,
    config: TrainingRunConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Train a model, select best checkpoint by val macro_f1, and evaluate on test."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(config.device_preference)
    model = model.to(device)

    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    label_names = [
        pipeline.label_encoder.decode(i)
        for i in range(pipeline.label_encoder.num_classes)
    ]

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    best_ckpt_path = output_dir / "best_model.pt"

    for epoch in range(1, config.num_epochs + 1):
        train_metrics = train_one_epoch(
            model=model,
            dataloader=pipeline.train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            max_grad_norm=config.max_grad_norm,
        )
        val_metrics = evaluate_model_metrics(
            model=model,
            dataloader=pipeline.val_loader,
            device=device,
            num_classes=pipeline.label_encoder.num_classes,
            label_names=label_names,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_accuracy": train_metrics.accuracy,
            "val_accuracy": val_metrics.accuracy,
            "val_macro_f1": val_metrics.macro_f1,
            "val_weighted_f1": val_metrics.weighted_f1,
        }
        history.append(epoch_record)

        if val_metrics.macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_metrics.macro_f1
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                best_ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                metadata={"val_macro_f1": best_val_macro_f1},
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    # Persist artifacts
    pipeline.vocab.save(output_dir / "vocab.json")
    pipeline.label_encoder.save(output_dir / "label_encoder.json")
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    # Load best checkpoint for held-out test evaluation
    load_checkpoint(best_ckpt_path, model=model, device_preference=config.device_preference)
    test_metrics = evaluate_model_metrics(
        model=model,
        dataloader=pipeline.test_loader,
        device=device,
        num_classes=pipeline.label_encoder.num_classes,
        label_names=label_names,
    )
    test_summary = _metrics_to_dict(test_metrics)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_summary, indent=2), encoding="utf-8"
    )

    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "test_metrics": test_summary,
    }


def compare_baseline_vs_transformer(config: TrainingRunConfig) -> dict[str, Any]:
    """Train and evaluate BaselineAttentionClassifier vs SupportIQTransformerClassifier."""
    set_seed(config.seed)
    pipeline = prepare_ticket_datasets(
        sources=config.sources,
        label_field=config.label_field,
        batch_size=config.batch_size,
        max_length=config.max_length,
        seed=config.seed,
    )

    base_dir = Path(config.artifact_dir)
    vocab_size = len(pipeline.vocab)
    num_classes = pipeline.label_encoder.num_classes

    baseline_model = BaselineAttentionClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        d_model=config.d_model,
        max_len=config.max_length,
        pad_token_id=pipeline.vocab.pad_id,
        dropout=config.dropout,
    )
    baseline_result = train_model_with_early_stopping(
        baseline_model, pipeline, config, base_dir / "baseline"
    )

    transformer_cfg = TransformerConfig(
        vocab_size=vocab_size,
        num_classes=num_classes,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        d_ff=config.d_ff,
        max_len=config.max_length,
        pad_token_id=pipeline.vocab.pad_id,
        dropout=config.dropout,
        learning_rate=config.learning_rate,
    )
    transformer_model = SupportIQTransformerClassifier(transformer_cfg)
    transformer_result = train_model_with_early_stopping(
        transformer_model, pipeline, config, base_dir / "custom_transformer"
    )

    comparison = {
        "sources": list(config.sources),
        "label_field": config.label_field,
        "baseline": baseline_result,
        "custom_transformer": transformer_result,
    }
    base_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "comparison_report.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )
    return comparison
