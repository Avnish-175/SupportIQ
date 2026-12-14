from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class PredictionResult:
    """Structured output returned by the inference service layer."""

    predicted_department: str
    predicted_priority: str
    confidence_score: float
    model_version: str


class BasePredictor(ABC):
    """Abstract inference interface consumed by the application backend."""

    @abstractmethod
    def predict(self, subject: str, body: str) -> PredictionResult:
        """Predict department, priority, and confidence for a support ticket."""
