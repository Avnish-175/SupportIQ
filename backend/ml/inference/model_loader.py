import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoTokenizer

from ml.inference.schemas import ModelUnavailableError, ModelVersionInfo
from ml.models.classifier import BaselineAttentionClassifier
from ml.models.distilbert import DistilBERTConfig, SupportIQDistilBERTClassifier
from ml.models.distilbert_lora import (
    DistilBERTLoRAConfig,
    SupportIQDistilBERTLoRAClassifier,
)
from ml.models.transformer import SupportIQTransformerClassifier, TransformerConfig
from ml.preprocessing.vocab import LabelEncoder, Vocabulary
from ml.utils.tensors import get_device


@dataclass
class LoadedModelBundle:
    """In-memory bundle of a loaded model, tokenizer/vocab, and label encoder."""

    info: ModelVersionInfo
    model: nn.Module
    label_encoder: LabelEncoder
    device: torch.device
    vocab: Vocabulary | None = None
    tokenizer: Any | None = None
    max_length: int = 128


def validate_artifacts_exist(info: ModelVersionInfo) -> None:
    """Verify required local artifact files exist before loading or activating."""
    root = Path(info.artifact_dir)
    if not root.exists():
        raise ModelUnavailableError("Model artifact directory does not exist.")

    required = ["label_encoder.json", "config.json"]
    if info.architecture in ("baseline", "custom_transformer"):
        required.extend(["best_model.pt", "vocab.json"])
    elif info.architecture == "distilbert":
        required.extend(["best_model.pt", "tokenizer"])
    elif info.architecture == "distilbert_lora":
        required.extend(["adapter", "classifier_head.pt", "tokenizer"])
    else:
        raise ModelUnavailableError(f"Unsupported architecture: {info.architecture}")

    for item in required:
        if not (root / item).exists():
            raise ModelUnavailableError(f"Missing required model artifact: {item}")


def load_model_bundle(
    info: ModelVersionInfo, device_preference: str = "auto"
) -> LoadedModelBundle:
    """Load a supported model from local artifacts without downloading."""
    validate_artifacts_exist(info)
    root = Path(info.artifact_dir)
    device = get_device(device_preference)
    label_encoder = LabelEncoder.load(root / "label_encoder.json")
    cfg_data = json.loads((root / "config.json").read_text(encoding="utf-8"))
    max_length = int(cfg_data.get("max_length", 128))

    if info.architecture == "baseline":
        vocab = Vocabulary.load(root / "vocab.json")
        model = BaselineAttentionClassifier(
            vocab_size=len(vocab),
            num_classes=label_encoder.num_classes,
            d_model=int(cfg_data.get("d_model", 128)),
            max_len=max_length,
            pad_token_id=vocab.pad_id,
            dropout=float(cfg_data.get("dropout", 0.2)),
        )
        ckpt = torch.load(root / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        return LoadedModelBundle(
            info=info,
            model=model,
            label_encoder=label_encoder,
            device=device,
            vocab=vocab,
            max_length=max_length,
        )

    if info.architecture == "custom_transformer":
        vocab = Vocabulary.load(root / "vocab.json")
        t_cfg = TransformerConfig(
            vocab_size=len(vocab),
            num_classes=label_encoder.num_classes,
            d_model=int(cfg_data.get("d_model", 128)),
            num_heads=int(cfg_data.get("num_heads", 4)),
            num_layers=int(cfg_data.get("num_layers", 2)),
            d_ff=int(cfg_data.get("d_ff", 256)),
            max_len=max_length,
            pad_token_id=vocab.pad_id,
            dropout=float(cfg_data.get("dropout", 0.1)),
        )
        model = SupportIQTransformerClassifier(t_cfg)
        ckpt = torch.load(root / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        return LoadedModelBundle(
            info=info,
            model=model,
            label_encoder=label_encoder,
            device=device,
            vocab=vocab,
            max_length=max_length,
        )

    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)

    if info.architecture == "distilbert":
        d_cfg = DistilBERTConfig(
            num_classes=label_encoder.num_classes,
            pretrained_model_name=str(
                cfg_data.get("pretrained_model_name", "distilbert-base-uncased")
            ),
            max_length=max_length,
            dropout=float(cfg_data.get("dropout", 0.2)),
            local_files_only=True,
        )
        model = SupportIQDistilBERTClassifier(d_cfg)
        ckpt = torch.load(root / "best_model.pt", map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        return LoadedModelBundle(
            info=info,
            model=model,
            label_encoder=label_encoder,
            device=device,
            tokenizer=tokenizer,
            max_length=max_length,
        )

    if info.architecture == "distilbert_lora":
        l_cfg = DistilBERTLoRAConfig(
            num_classes=label_encoder.num_classes,
            pretrained_model_name=str(
                cfg_data.get("pretrained_model_name", "distilbert-base-uncased")
            ),
            max_length=max_length,
            dropout=float(cfg_data.get("dropout", 0.2)),
            r=int(cfg_data.get("r", 8)),
            lora_alpha=int(cfg_data.get("lora_alpha", 16)),
            lora_dropout=float(cfg_data.get("lora_dropout", 0.1)),
            local_files_only=True,
        )
        model = SupportIQDistilBERTLoRAClassifier.load_adapter(
            root, config=l_cfg, device=device
        )
        model.eval()
        return LoadedModelBundle(
            info=info,
            model=model,
            label_encoder=label_encoder,
            device=device,
            tokenizer=tokenizer,
            max_length=max_length,
        )

    raise ModelUnavailableError(f"Unsupported architecture: {info.architecture}")
