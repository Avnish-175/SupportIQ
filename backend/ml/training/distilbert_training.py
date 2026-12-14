import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from ml.datasets.distilbert_dataset import build_distilbert_dataloaders
from ml.datasets.pipeline import PreparedDataPipeline, prepare_ticket_datasets
from ml.datasets.splitter import DatasetSplits
from ml.evaluation.metrics import (
    ClassificationMetrics,
    EpochMetrics,
    evaluate_model_metrics,
    measure_inference_latency,
)
from ml.models.distilbert import DistilBERTConfig, SupportIQDistilBERTClassifier
from ml.preprocessing.vocab import LabelEncoder
from ml.training.run_training import (
    TrainingRunConfig,
    compare_baseline_vs_transformer,
    set_seed,
)
from ml.training.trainer import load_checkpoint, save_checkpoint
from ml.utils.tensors import get_device


@dataclass(frozen=True)
class DistilBERTTrainingConfig:
    """Fine-tuning configuration tuned for 8 GB RAM / RTX 2050 (4 GB VRAM)."""

    pretrained_model_name: str = "distilbert-base-uncased"
    sources: tuple[str, ...] = ("banking77", "bitext")
    label_field: str = "intent_label"
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
    max_length: int = 128
    dropout: float = 0.2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 5
    patience: int = 2
    use_fp16: bool = True
    seed: int = 42
    device_preference: str = "auto"
    artifact_dir: str = "ml/checkpoints/distilbert"

    def __post_init__(self) -> None:
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("sources must contain at least one unique dataset.")
        if self.label_field not in {"intent_label", "department_label"}:
            raise ValueError("Unsupported label_field.")
        for name, value in {
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "max_length": self.max_length,
            "num_epochs": self.num_epochs,
            "patience": self.patience,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not self.pretrained_model_name.strip():
            raise ValueError("pretrained_model_name must be non-empty.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")
        if self.learning_rate <= 0 or self.max_grad_norm <= 0 or self.weight_decay < 0:
            raise ValueError("Invalid optimizer or gradient clipping configuration.")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer.")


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


def _train_distilbert_epoch(
    model: nn.Module,
    dataloader: DataLoader[dict[str, torch.Tensor]],
    optimizer: AdamW,
    criterion: nn.Module,
    device: torch.device,
    *,
    gradient_accumulation_steps: int = 2,
    max_grad_norm: float = 1.0,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> EpochMetrics:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    optimizer.zero_grad(set_to_none=True)

    total_batches = len(dataloader)
    progress_interval = max(1, total_batches // 10)
    print(f"[DistilBERT] Training batches: {total_batches}", flush=True)

    for step, batch in enumerate(dataloader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            loss = criterion(logits, labels) / float(gradient_accumulation_steps)

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if step % gradient_accumulation_steps == 0 or step == len(dataloader):
            remainder = len(dataloader) % gradient_accumulation_steps
            if remainder and step == len(dataloader):
                correction = float(gradient_accumulation_steps) / float(remainder)
                for parameter in model.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(correction)
            if scaler is not None and use_amp:
                scaler.unscale_(optimizer)
            if max_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if scaler is not None and use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        batch_size = labels.size(0)
        total_loss += float(loss.item()) * float(gradient_accumulation_steps) * batch_size
        total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
        total_samples += batch_size

        if step % progress_interval == 0 or step == total_batches:
            percent = 100.0 * step / total_batches
            print(f"[DistilBERT] Batch {step}/{total_batches} ({percent:.0f}%)", flush=True)

    if total_samples == 0:
        return EpochMetrics(loss=0.0, accuracy=0.0, total_samples=0)
    return EpochMetrics(
        loss=total_loss / total_samples,
        accuracy=float(total_correct) / float(total_samples),
        total_samples=total_samples,
    )


def train_and_evaluate_distilbert(
    config: DistilBERTTrainingConfig,
    *,
    splits: DatasetSplits | None = None,
    label_encoder: LabelEncoder | None = None,
) -> dict[str, Any]:
    """Fine-tune DistilBERT with early stopping and evaluate on the held-out test split."""
    set_seed(config.seed)
    start_time = time.perf_counter()

    if (splits is None) != (label_encoder is None):
        raise ValueError("splits and label_encoder must either both be provided or both be omitted.")

    if splits is None and label_encoder is None:
        pipeline = prepare_ticket_datasets(
            sources=config.sources,
            label_field=config.label_field,
            batch_size=config.batch_size,
            max_length=config.max_length,
            seed=config.seed,
        )
        splits = pipeline.splits
        label_encoder = pipeline.label_encoder

    if not splits.train or not splits.validation or not splits.test:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    loaders = build_distilbert_dataloaders(
        splits=splits,
        label_encoder=label_encoder,
        pretrained_model_name=config.pretrained_model_name,
        label_field=config.label_field,
        max_length=config.max_length,
        batch_size=config.batch_size,
    )

    device = get_device(config.device_preference)
    use_amp = config.use_fp16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    model_cfg = DistilBERTConfig(
        num_classes=label_encoder.num_classes,
        pretrained_model_name=config.pretrained_model_name,
        max_length=config.max_length,
        dropout=config.dropout,
    )
    model = SupportIQDistilBERTClassifier(model_cfg).to(device)
    parameter_stats = {
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    label_names = [label_encoder.decode(i) for i in range(label_encoder.num_classes)]
    output_dir = Path(config.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = output_dir / "best_model.pt"

    best_val_macro_f1 = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, config.num_epochs + 1):
        print(f"[DistilBERT] Epoch {epoch}/{config.num_epochs} started", flush=True)
        train_metrics = _train_distilbert_epoch(
            model=model,
            dataloader=loaders.train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            max_grad_norm=config.max_grad_norm,
            use_amp=use_amp,
            scaler=scaler,
        )
        if train_metrics.total_samples == 0:
            raise ValueError("DistilBERT training loader produced no samples.")
        val_metrics = evaluate_model_metrics(
            model=model,
            dataloader=loaders.val_loader,
            device=device,
            num_classes=label_encoder.num_classes,
            label_names=label_names,
        )

        if val_metrics.total_samples == 0:
            raise ValueError("DistilBERT validation loader produced no samples.")

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_metrics.loss,
                "train_accuracy": train_metrics.accuracy,
                "val_accuracy": val_metrics.accuracy,
                "val_macro_f1": val_metrics.macro_f1,
                "val_weighted_f1": val_metrics.weighted_f1,
            }
        )

        print(
            f"[DistilBERT] Epoch {epoch} complete | "
            f"train_loss={train_metrics.loss:.4f} | "
            f"val_macro_f1={val_metrics.macro_f1:.4f}",
            flush=True,
        )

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
    loaders.tokenizer.save_pretrained(output_dir / "tokenizer")
    label_encoder.save(output_dir / "label_encoder.json")
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )

    load_checkpoint(
        best_ckpt_path, model=model, device_preference=config.device_preference
    )
    inference_latency = measure_inference_latency(model, loaders.val_loader, device)
    test_metrics = evaluate_model_metrics(
        model=model,
        dataloader=loaders.test_loader,
        device=device,
        num_classes=label_encoder.num_classes,
        label_names=label_names,
    )
    if test_metrics.total_samples == 0:
        raise ValueError("DistilBERT test loader produced no samples.")
    test_summary = _metrics_to_dict(test_metrics)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_summary, indent=2), encoding="utf-8"
    )

    duration_seconds = time.perf_counter() - start_time
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "duration_seconds": duration_seconds,
        "parameter_stats": parameter_stats,
        "inference_latency": inference_latency,
        "test_metrics": test_summary,
    }


def compare_all_models(
    custom_config: TrainingRunConfig | None = None,
    distilbert_config: DistilBERTTrainingConfig | None = None,
    *,
    prepared_pipeline: PreparedDataPipeline | None = None,
) -> dict[str, Any]:
    """Compare BaselineAttentionClassifier, SupportIQTransformerClassifier, and DistilBERT."""
    custom_cfg = custom_config or TrainingRunConfig()
    distil_cfg = distilbert_config or DistilBERTTrainingConfig(
        sources=custom_cfg.sources,
        label_field=custom_cfg.label_field,
        seed=custom_cfg.seed,
    )

    shared_fields = ("sources", "label_field", "seed", "max_length")
    mismatches = [
        field for field in shared_fields
        if getattr(custom_cfg, field) != getattr(distil_cfg, field)
    ]
    if mismatches:
        raise ValueError("Three-model comparison settings must match for: " + ", ".join(mismatches))

    pipeline = prepared_pipeline or prepare_ticket_datasets(
        sources=distil_cfg.sources,
        label_field=distil_cfg.label_field,
        batch_size=custom_cfg.batch_size,
        max_length=distil_cfg.max_length,
        seed=distil_cfg.seed,
    )
    if (
        pipeline.report.get("sources") != list(distil_cfg.sources)
        or pipeline.report.get("label_field") != distil_cfg.label_field
    ):
        raise ValueError("prepared_pipeline source or label configuration does not match the comparison.")
    base_comparison = compare_baseline_vs_transformer(custom_cfg, prepared_pipeline=pipeline)
    distilbert_result = train_and_evaluate_distilbert(
        distil_cfg,
        splits=pipeline.splits,
        label_encoder=pipeline.label_encoder,
    )

    full_comparison = {
        "sources": list(distil_cfg.sources),
        "label_field": distil_cfg.label_field,
        "dataset_report": pipeline.report,
        "baseline": base_comparison["baseline"],
        "custom_transformer": base_comparison["custom_transformer"],
        "distilbert": distilbert_result,
    }
    out_dir = Path(distil_cfg.artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison_report.json").write_text(
        json.dumps(full_comparison, indent=2), encoding="utf-8"
    )
    return full_comparison
