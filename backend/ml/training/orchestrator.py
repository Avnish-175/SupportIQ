import gc
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import torch

from ml.datasets.pipeline import (
    SUPPORTED_SOURCES,
    PreparedDataPipeline,
    prepare_ticket_datasets,
)
from ml.models.classifier import BaselineAttentionClassifier
from ml.models.transformer import SupportIQTransformerClassifier, TransformerConfig
from ml.training.distilbert_lora_training import (
    DistilBERTLoRATrainingConfig,
    train_and_evaluate_distilbert_lora,
)
from ml.training.distilbert_training import (
    DistilBERTTrainingConfig,
    train_and_evaluate_distilbert,
)
from ml.training.run_training import (
    TrainingRunConfig,
    set_seed,
    train_model_with_early_stopping,
)


@dataclass(frozen=True)
class OrchestratedRunConfig:
    """Unified configuration for controlled multi-architecture training & evaluation."""

    run_id: str
    architectures: tuple[str, ...] = (
        "baseline",
        "custom_transformer",
        "distilbert",
        "distilbert_lora",
    )
    sources: tuple[str, ...] = ("banking77", "bitext")
    label_field: str = "intent_label"
    seed: int = 42
    max_length: int = 128
    batch_size_custom: int = 8
    batch_size_hf: int = 4
    gradient_accumulation_steps: int = 2
    num_epochs_custom: int = 10
    num_epochs_hf: int = 5
    patience: int = 2
    device_preference: str = "auto"
    base_artifact_dir: str = "ml/checkpoints/runs"

    def __post_init__(self) -> None:
        allowed_architectures = {
            "baseline", "custom_transformer", "distilbert", "distilbert_lora"
        }
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", self.run_id):
            raise ValueError("run_id must be a safe 1-64 character identifier.")
        if not self.architectures or len(set(self.architectures)) != len(self.architectures):
            raise ValueError("architectures must be non-empty and unique.")
        unsupported = set(self.architectures) - allowed_architectures
        if unsupported:
            raise ValueError(f"Unsupported architecture(s): {sorted(unsupported)}.")
        if not self.sources or len(set(self.sources)) != len(self.sources):
            raise ValueError("sources must be non-empty and unique.")
        unsupported_sources = set(self.sources) - SUPPORTED_SOURCES
        if unsupported_sources:
            raise ValueError(f"Unsupported dataset source(s): {sorted(unsupported_sources)}.")
        if self.label_field not in {"intent_label", "department_label"}:
            raise ValueError("Unsupported label_field.")
        for name, value in {
            "seed": self.seed,
            "max_length": self.max_length,
            "batch_size_custom": self.batch_size_custom,
            "batch_size_hf": self.batch_size_hf,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_epochs_custom": self.num_epochs_custom,
            "num_epochs_hf": self.num_epochs_hf,
            "patience": self.patience,
        }.items():
            if type(value) is not int or (name != "seed" and value < 1):
                raise ValueError(f"{name} must be {'an integer' if name == 'seed' else 'a positive integer'}.")
        if self.device_preference not in {"auto", "cuda", "cpu"}:
            raise ValueError("device_preference must be one of: auto, cuda, cpu.")
        if not self.base_artifact_dir.strip():
            raise ValueError("base_artifact_dir must be non-empty.")


def _measure_dir_bytes(path: Path) -> int | None:
    if not path.exists():
        return None
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _count_params(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable_parameters": trainable, "total_parameters": total}


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        f"# SupportIQ Model Comparison Report ({report['run_id']})",
        "",
        f"- **Sources**: {', '.join(report['sources'])}",
        f"- **Label Field**: `{report['label_field']}`",
        f"- **Created At**: {report['created_at']}",
        "",
        "| Architecture | Status | Accuracy | Macro F1 | Weighted F1 | Run Duration (s) | Inference (ms/sample) | Size (bytes) | Trainable Params |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for arch, entry in report["results"].items():
        if entry.get("status") != "completed":
            lines.append(f"| {arch} | failed | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
            continue
        tm = entry["test_metrics"]
        dur = entry.get("duration_seconds")
        size = entry.get("storage_size_bytes")
        params = entry.get("parameter_stats", {}).get("trainable_parameters")
        latency = entry.get("inference_latency", {}).get("milliseconds_per_sample")
        lines.append(
            f"| {arch} | completed | {tm['accuracy']:.4f} | {tm['macro_f1']:.4f} | "
            f"{tm['weighted_f1']:.4f} | "
            f"{f'{dur:.2f}' if dur is not None else 'unavailable'} | "
            f"{latency if latency is not None else 'unavailable'} | "
            f"{size if size is not None else 'unavailable'} | "
            f"{params if params is not None else 'unavailable'} |"
        )
    return "\n".join(lines) + "\n"


def run_controlled_training(config: OrchestratedRunConfig) -> dict[str, Any]:
    """Run controlled training and evaluation across requested architectures."""
    base_dir = Path(config.base_artifact_dir).resolve()
    run_dir = base_dir / config.run_id
    if run_dir.exists() or run_dir.is_symlink():
        raise FileExistsError(
            f"Run directory already exists and will not be overwritten: {run_dir}"
        )

    # Prepare shared data before creating the run directory. A dataset/download/
    # preprocessing failure must not leave an empty directory that blocks retries.
    pipeline: PreparedDataPipeline = prepare_ticket_datasets(
        sources=config.sources,
        label_field=config.label_field,
        batch_size=config.batch_size_custom,
        max_length=config.max_length,
        seed=config.seed,
    )
    run_dir.mkdir(parents=True, exist_ok=False)

    (run_dir / "dataset_report.json").write_text(
        json.dumps(pipeline.report, indent=2), encoding="utf-8"
    )
    (run_dir / "orchestrator_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )

    results: dict[str, Any] = {}
    vocab_size = len(pipeline.vocab)
    num_classes = pipeline.label_encoder.num_classes

    for arch in config.architectures:
        arch_dir = run_dir / arch
        model: torch.nn.Module | None = None
        try:
            print(f"[SupportIQ] Starting {arch} ({len(results) + 1}/{len(config.architectures)})")
            # Reset RNGs for each architecture so initialization and shuffled
            # training batches start from the same reproducible seed.
            set_seed(config.seed)
            start = time.perf_counter()
            if arch == "baseline":
                t_cfg = TrainingRunConfig(
                    sources=config.sources,
                    label_field=config.label_field,
                    batch_size=config.batch_size_custom,
                    max_length=config.max_length,
                    num_epochs=config.num_epochs_custom,
                    patience=config.patience,
                    seed=config.seed,
                    device_preference=config.device_preference,
                    artifact_dir=str(arch_dir),
                )
                model = BaselineAttentionClassifier(
                    vocab_size=vocab_size,
                    num_classes=num_classes,
                    d_model=t_cfg.d_model,
                    max_len=t_cfg.max_length,
                    pad_token_id=pipeline.vocab.pad_id,
                    dropout=t_cfg.dropout,
                )
                p_stats = _count_params(model)
                res = train_model_with_early_stopping(model, pipeline, t_cfg, arch_dir)
                res["parameter_stats"] = p_stats
                res["duration_seconds"] = time.perf_counter() - start
            elif arch == "custom_transformer":
                t_cfg = TrainingRunConfig(
                    sources=config.sources,
                    label_field=config.label_field,
                    batch_size=config.batch_size_custom,
                    max_length=config.max_length,
                    num_epochs=config.num_epochs_custom,
                    patience=config.patience,
                    seed=config.seed,
                    device_preference=config.device_preference,
                    artifact_dir=str(arch_dir),
                )
                model = SupportIQTransformerClassifier(
                    TransformerConfig(
                        vocab_size=vocab_size,
                        num_classes=num_classes,
                        d_model=t_cfg.d_model,
                        num_heads=t_cfg.num_heads,
                        num_layers=t_cfg.num_layers,
                        d_ff=t_cfg.d_ff,
                        max_len=t_cfg.max_length,
                        pad_token_id=pipeline.vocab.pad_id,
                        dropout=t_cfg.dropout,
                        learning_rate=t_cfg.learning_rate,
                    )
                )
                p_stats = _count_params(model)
                res = train_model_with_early_stopping(model, pipeline, t_cfg, arch_dir)
                res["parameter_stats"] = p_stats
                res["duration_seconds"] = time.perf_counter() - start
            elif arch == "distilbert":
                d_cfg = DistilBERTTrainingConfig(
                    sources=config.sources,
                    label_field=config.label_field,
                    batch_size=config.batch_size_hf,
                    gradient_accumulation_steps=config.gradient_accumulation_steps,
                    max_length=config.max_length,
                    num_epochs=config.num_epochs_hf,
                    patience=config.patience,
                    seed=config.seed,
                    device_preference=config.device_preference,
                    artifact_dir=str(arch_dir),
                )
                res = train_and_evaluate_distilbert(
                    d_cfg, splits=pipeline.splits, label_encoder=pipeline.label_encoder
                )
            elif arch == "distilbert_lora":
                l_cfg = DistilBERTLoRATrainingConfig(
                    sources=config.sources,
                    label_field=config.label_field,
                    batch_size=config.batch_size_hf,
                    gradient_accumulation_steps=config.gradient_accumulation_steps,
                    max_length=config.max_length,
                    num_epochs=config.num_epochs_hf,
                    patience=config.patience,
                    seed=config.seed,
                    device_preference=config.device_preference,
                    artifact_dir=str(arch_dir),
                )
                res = train_and_evaluate_distilbert_lora(
                    l_cfg, splits=pipeline.splits, label_encoder=pipeline.label_encoder
                )
            else:
                raise ValueError(f"Unsupported architecture: {arch}")

            if (
                not isinstance(res, dict)
                or not isinstance(res.get("test_metrics"), dict)
                or "macro_f1" not in res["test_metrics"]
                or res.get("best_val_macro_f1") is None
                or not isinstance(res.get("inference_latency"), dict)
                or res["inference_latency"].get("milliseconds_per_sample") is None
            ):
                raise ValueError("Training returned incomplete validation/test metrics.")
            res["status"] = "completed"
            res["storage_size_bytes"] = _measure_dir_bytes(arch_dir)
            results[arch] = res
            print(f"[SupportIQ] Completed {arch}: macro_f1={res['test_metrics']['macro_f1']:.4f}")
        except torch.cuda.OutOfMemoryError as exc:
            results[arch] = {
                "status": "failed",
                "error_type": "cuda_oom",
                "error": str(exc),
            }
            print(f"[SupportIQ] Failed {arch} (CUDA OOM): {exc}")
        except Exception as exc:
            results[arch] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            print(f"[SupportIQ] Failed {arch}: {exc}")
        finally:
            # Drop the orchestrator's model reference before collecting memory.
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    report = {
        "run_id": config.run_id,
        "sources": list(config.sources),
        "label_field": config.label_field,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "results": results,
    }
    (run_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (run_dir / "comparison_report.md").write_text(
        _format_markdown_report(report), encoding="utf-8"
    )
    return report
