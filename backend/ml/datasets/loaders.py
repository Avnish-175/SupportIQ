from abc import ABC, abstractmethod
from typing import Any

from ml.datasets.schema import UnifiedTicketRecord
from ml.preprocessing.label_mapping import map_intent_to_department, normalize_label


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
            raw_text = str(row.get("text", ""))
            raw_label_id = row.get("label")
            original_label = (
                label_feature.int2str(raw_label_id)
                if hasattr(label_feature, "int2str") and raw_label_id is not None
                else str(raw_label_id)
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
                    original_label=original_label,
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
            raw_text = str(row.get("instruction", ""))
            original_intent = row.get("intent")
            original_category = row.get("category")
            original_label = (
                f"{original_category}:{original_intent}"
                if original_category and original_intent
                else str(original_intent or original_category or "")
            )
            intent = normalize_label(str(original_intent)) if original_intent else None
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
