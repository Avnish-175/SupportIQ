from dataclasses import dataclass
from datetime import datetime


class ModelUnavailableError(RuntimeError):
    """Raised when no active model is configured or local artifacts are missing."""


@dataclass(frozen=True)
class PredictionCandidate:
    """Single candidate intent label and confidence score."""

    label: str
    confidence: float


@dataclass(frozen=True)
class TriagePrediction:
    """Advisory intent classification and suggested department."""

    predicted_intent: str
    confidence: float
    top_k: list[PredictionCandidate]
    suggested_department: str | None
    model_name: str
    model_version: str
    predicted_at: datetime


@dataclass(frozen=True)
class ModelVersionInfo:
    """Metadata for a registered local model version."""

    model_name: str
    architecture: str  # "baseline", "custom_transformer", "distilbert", "distilbert_lora"
    version: str
    artifact_dir: str
    label_field: str = "intent_label"
    is_active: bool = False
    created_at: datetime | None = None
