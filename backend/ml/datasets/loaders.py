from abc import ABC, abstractmethod
from typing import Any

from ml.datasets.schema import UnifiedTicketRecord
from ml.preprocessing.label_mapping import map_intent_to_department, normalize_label


def _as_text(value: Any) -> str:
    """Convert dataset text safely without turning missing values into the word 'None'."""
    return "" if value is None else str(value)


class BaseUnifiedDatasetLoader(ABC):
    """Abstract interface for loading datasets into UnifiedTicketRecord."""

    source_name: str

    @abstractmethod
    def load(self, split: str = "train") -> list[UnifiedTicketRecord]:
        """Load records from the dataset source without fabricating missing labels."""


class Banking77Loader(BaseUnifiedDatasetLoader):
    """Loader for the Banking77 customer intent classification dataset."""

    source_name = "banking77"

    def load(self, split: str = "train") -> list[UnifiedTicketRecord]:
        from datasets import load_dataset

        dataset: Any = load_dataset("PolyAI/banking77", split=split)
        label_feature = dataset.features["label"]
        records: list[UnifiedTicketRecord] = []

        for row in dataset:
            raw_text = _as_text(row.get("text"))
            raw_label_id = row.get("label")
            original_label = (
                label_feature.int2str(raw_label_id)
                if hasattr(label_feature, "int2str") and raw_label_id is not None
                else _as_text(raw_label_id)
            )
            intent = normalize_label(original_label)
            department = map_intent_to_department(intent)

            records.append(
                UnifiedTicketRecord(
                    ticket_text=raw_text,
                    intent_label=intent,
                    department_label=department,
                    urgency_label=None,
                    sentiment_label=None,
                    source_dataset=self.source_name,
                    original_label=original_label or None,
                )
            )
        return records


class BitextSupportLoader(BaseUnifiedDatasetLoader):
    """Loader for the Bitext Customer Support dataset."""

    source_name = "bitext_customer_support"

    def load(self, split: str = "train") -> list[UnifiedTicketRecord]:
        from datasets import load_dataset

        dataset: Any = load_dataset(
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            split=split,
        )
        records: list[UnifiedTicketRecord] = []

        for row in dataset:
            raw_text = _as_text(row.get("instruction"))
            original_intent = row.get("intent")
            original_category = row.get("category")
            intent_text = _as_text(original_intent)
            category_text = _as_text(original_category)
            original_label = (
                f"{category_text}:{intent_text}"
                if category_text and intent_text
                else intent_text or category_text
            )
            intent = normalize_label(intent_text) if intent_text else None
            department = map_intent_to_department(intent) if intent else None

            records.append(
                UnifiedTicketRecord(
                    ticket_text=raw_text,
                    intent_label=intent,
                    department_label=department,
                    urgency_label=None,
                    sentiment_label=None,
                    source_dataset=self.source_name,
                    original_label=original_label or None,
                )
            )
        return records
