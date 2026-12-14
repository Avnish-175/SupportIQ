from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BasePreprocessor(ABC):
    """Abstract interface for cleaning and normalizing ticket text."""

    @abstractmethod
    def clean_text(self, text: str) -> str:
        """Normalize whitespace, strip artifacts, and sanitize text."""


class BaseTokenizer(ABC):
    """Placeholder interface for Transformer tokenization."""

    @abstractmethod
    def tokenize(self, texts: List[str], max_length: int = 256) -> Dict[str, Any]:
        """Tokenize a batch of texts into model-ready tensors."""
