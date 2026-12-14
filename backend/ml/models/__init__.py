from abc import ABC, abstractmethod
from typing import Any, Dict

from ml.models.distilbert import DistilBERTConfig, SupportIQDistilBERTClassifier
from ml.models.distilbert_lora import (
    DistilBERTLoRAConfig,
    SupportIQDistilBERTLoRAClassifier,
)
from ml.models.transformer import (
    MultiHeadSelfAttention,
    PositionWiseFeedForward,
    SupportIQTransformerClassifier,
    TransformerConfig,
    TransformerEncoder,
    TransformerEncoderLayer,
)

__all__ = [
    "BaseTicketModel",
    "MultiHeadSelfAttention",
    "PositionWiseFeedForward",
    "TransformerEncoderLayer",
    "TransformerEncoder",
    "TransformerConfig",
    "SupportIQTransformerClassifier",
    "DistilBERTConfig",
    "SupportIQDistilBERTClassifier",
    "DistilBERTLoRAConfig",
    "SupportIQDistilBERTLoRAClassifier",
]


class BaseTicketModel(ABC):
    """Abstract base class for SupportIQ Transformer classification models."""

    @abstractmethod
    def load_weights(self, artifact_path: str, device: str = "cpu") -> None:
        """Load model weights or PEFT adapters from disk."""

    @abstractmethod
    def forward(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Run a forward pass on tokenized inputs."""
