from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class TicketSample:
    """Represents a single labeled support ticket sample for training/evaluation."""

    ticket_id: str
    subject: str
    body: str
    department: str
    priority: str


class BaseDatasetLoader(ABC):
    """Abstract interface for loading ticket datasets."""

    @abstractmethod
    def load(self, source: str) -> List[TicketSample]:
        """Load ticket samples from the given source path or identifier."""

    @abstractmethod
    def split(
        self, samples: List[TicketSample], val_ratio: float = 0.2
    ) -> Dict[str, List[TicketSample]]:
        """Split samples into train and validation subsets."""
