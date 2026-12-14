import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW

from ml.datasets.distilbert_dataset import build_distilbert_dataloaders
from ml.datasets.pipeline import prepare_ticket_datasets
from ml.datasets.splitter import DatasetSplits
from ml.evaluation.metrics import evaluate_model_metrics, measure_inference_latency
from ml.models.distilbert_lora import (
    DistilBERTLoRAConfig,
    SupportIQDistilBERTLoRAClassifier,
)
from ml.preprocessing.vocab import LabelEncoder
from ml.training.distilbert_training import (
    DistilBERTTrainingConfig,
    _metrics_to_dict,
    _train_distilbert_epoch,
    compare_all_models,
)
from ml.training.run_training import TrainingRunConfig, set_seed
from ml.training.trainer import load_checkpoint, save_checkpoint
from ml.utils.tensors import get_device


@dataclass(frozen=True)
class DistilBERTLoRATrainingConfig:
    """LoRA fine-tuning configuration tuned for 8 GB RAM / RTX 2050 (4 GB VRAM)."""

    pretrained_model_name: str = "distilbert-base-uncased"
    sources: tuple[str, ...] = ("banking77", "bitext")
    label_field: str = "intent_label"
    batch_size: int = 4
    gradient_accumulation_steps: int = 2
    max_length: int = 128
    dropout: float = 0.2
    r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    bias: str = "none"
    target_modules: tuple[str, ...] = ("q_lin", "k_lin", "v_lin", "out_lin")
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    num_epochs: int = 5
    patience: int = 2
    use_fp16: bool = True
    seed: int = 42
    device_preference: str = "auto"
    artifact_dir: str = "ml/checkpoints/distilbert_lora"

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
            "r": self.r,
            "lora_alpha": self.lora_alpha,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if not self.pretrained_model_name.strip():
            raise ValueError("pretrained_model_name must be non-empty.")
        if not math.isfinite(self.dropout) or not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be finite and in [0, 1).")
        if not math.isfinite(self.lora_dropout) or not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be finite and in [0, 1).")
        if self.bias not in {"none", "all", "lora_only"}:
            raise ValueError("Unsupported LoRA bias setting.")
        allowed_targets = {"q_lin", "k_lin", "v_lin", "out_lin"}
        if (
            not self.target_modules
            or len(set(self.target_modules)) != len(self.target_modules)
            or not set(self.target_modules).issubset(allowed_targets)
        ):
            raise ValueError("target_modules must be unique supported DistilBERT attention projections.")
        if (
            not math.isfinite(self.learning_rate) or self.learning_rate <= 0
            or not math.isfinite(self.weight_decay) or self.weight_decay < 0
            or not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("Invalid optimizer or gradient clipping configuration.")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer.")


def train_and_evaluate_distilbert_lora(
    config: DistilBERTLoRATrainingConfig,
    *,
    splits: DatasetSplits | None = None,
    label_encoder: LabelEncoder | None = None,
) -> dict[str, Any]:
    """Fine-tune LoRA-adapted DistilBERT optimizing trainable parameters only."""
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

    lora_cfg = DistilBERTLoRAConfig(
        num_classes=label_encoder.num_classes,
        pretrained_model_name=config.pretrained_model_name,
        max_length=config.max_length,
        dropout=config.dropout,
        r=config.r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias=config.bias,
        target_modules=config.target_modules,
    )
    model = SupportIQDistilBERTLoRAClassifier(lora_cfg).to(device)
    param_stats = model.parameter_stats()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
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
        print(f"[DistilBERT-LoRA] Epoch {epoch}/{config.num_epochs} started", flush=True)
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
        val_metrics = evaluate_model_metrics(
            model=model,
            dataloader=loaders.val_loader,
            device=device,
            num_classes=label_encoder.num_classes,
            label_names=label_names,
        )

        print(
            f"[DistilBERT-LoRA] Epoch {epoch} complete | "
            f"train_loss={train_metrics.loss:.4f} | "
            f"val_macro_f1={val_metrics.macro_f1:.4f}",
            flush=True,
        )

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
            model.save_adapter(output_dir)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config.patience:
                break

    loaders.tokenizer.save_pretrained(output_dir / "tokenizer")
    label_encoder.save(output_dir / "label_encoder.json")
    (output_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (output_dir / "parameter_stats.json").write_text(
        json.dumps(param_stats, indent=2), encoding="utf-8"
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
        raise ValueError("LoRA test loader produced no samples.")
    test_summary = _metrics_to_dict(test_metrics)
    (output_dir / "test_metrics.json").write_text(
        json.dumps(test_summary, indent=2), encoding="utf-8"
    )

    duration_seconds = time.perf_counter() - start_time
    return {
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_macro_f1,
        "duration_seconds": duration_seconds,
        "parameter_stats": param_stats,
        "inference_latency": inference_latency,
        "test_metrics": test_summary,
    }


def compare_all_four_models(
    custom_config: TrainingRunConfig | None = None,
    distilbert_config: DistilBERTTrainingConfig | None = None,
    lora_config: DistilBERTLoRATrainingConfig | None = None,
) -> dict[str, Any]:
    """Compare Baseline, Custom Transformer, Full DistilBERT, and LoRA DistilBERT."""
    custom_cfg = custom_config or TrainingRunConfig()
    distil_cfg = distilbert_config or DistilBERTTrainingConfig(
        sources=custom_cfg.sources,
        label_field=custom_cfg.label_field,
        seed=custom_cfg.seed,
    )
    lora_cfg = lora_config or DistilBERTLoRATrainingConfig(
        sources=custom_cfg.sources,
        label_field=custom_cfg.label_field,
        seed=custom_cfg.seed,
    )

    shared_fields = ("sources", "label_field", "seed", "max_length")
    mismatches = [
        field
        for field in shared_fields
        if getattr(custom_cfg, field) != getattr(distil_cfg, field)
        or getattr(custom_cfg, field) != getattr(lora_cfg, field)
    ]
    if mismatches:
        raise ValueError(
            "Four-model comparison settings must match for: "
            + ", ".join(mismatches)
        )

    # Prepare one canonical split/label mapping and pass it to every model.
    pipeline = prepare_ticket_datasets(
        sources=custom_cfg.sources,
        label_field=custom_cfg.label_field,
        batch_size=custom_cfg.batch_size,
        max_length=custom_cfg.max_length,
        seed=custom_cfg.seed,
    )
    three_way = compare_all_models(
        custom_cfg,
        distil_cfg,
        prepared_pipeline=pipeline,
    )
    lora_result = train_and_evaluate_distilbert_lora(
        lora_cfg,
        splits=pipeline.splits,
        label_encoder=pipeline.label_encoder,
    )

    four_way = {
        "sources": list(lora_cfg.sources),
        "label_field": lora_cfg.label_field,
        "baseline": three_way["baseline"],
        "custom_transformer": three_way["custom_transformer"],
        "distilbert": three_way["distilbert"],
        "distilbert_lora": lora_result,
    }
    out_dir = Path(lora_cfg.artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison_report.json").write_text(
        json.dumps(four_way, indent=2), encoding="utf-8"
    )
    return four_way
