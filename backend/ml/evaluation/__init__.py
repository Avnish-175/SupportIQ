from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class EvaluationReport:
    """Structured evaluation metrics for a trained model."""

    accuracy: float
    macro_f1: float
    details: Dict[str, Any]


class BaseEvaluator(ABC):
    """Abstract interface for evaluating ticket classification models."""

    @abstractmethod
    def evaluate(
        self, predictions: List[str], references: List[str]
    ) -> EvaluationReport:
        """Compute classification metrics from predictions and ground-truth labels."""
