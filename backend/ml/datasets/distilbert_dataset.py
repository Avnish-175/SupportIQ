from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

from ml.datasets.schema import UnifiedTicketRecord
from ml.datasets.splitter import DatasetSplits
from ml.preprocessing.vocab import LabelEncoder


class DistilBERTDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset that tokenizes UnifiedTicketRecord for DistilBERT."""

    def __init__(
        self,
        records: list[UnifiedTicketRecord],
        tokenizer: PreTrainedTokenizerBase,
        label_encoder: LabelEncoder,
        *,
        label_field: str = "intent_label",
        max_length: int = 128,
    ) -> None:
        self.tokenizer = tokenizer
        self.label_encoder = label_encoder
        self.label_field = label_field
        self.max_length = max_length

        known_labels = set(label_encoder.label_to_idx.keys())
        self.samples = [
            r
            for r in records
            if getattr(r, label_field, None) in known_labels
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        encoded = self.tokenizer(
            record.ticket_text,
            truncation=True,
            max_length=self.max_length,
        )
        raw_label = str(getattr(record, self.label_field))
        encoded["labels"] = self.label_encoder.encode(raw_label)
        return encoded


@dataclass(frozen=True)
class DistilBERTDataLoaders:
    """Train, validation, and test DataLoaders with dynamic padding."""

    train_loader: DataLoader[dict[str, torch.Tensor]]
    val_loader: DataLoader[dict[str, torch.Tensor]]
    test_loader: DataLoader[dict[str, torch.Tensor]]
    tokenizer: PreTrainedTokenizerBase


def build_distilbert_dataloaders(
    splits: DatasetSplits,
    label_encoder: LabelEncoder,
    *,
    pretrained_model_name: str = "distilbert-base-uncased",
    label_field: str = "intent_label",
    max_length: int = 128,
    batch_size: int = 4,
    num_workers: int = 0,
) -> DistilBERTDataLoaders:
    """Create DistilBERT DataLoaders from existing leakage-free DatasetSplits."""
    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")

    train_ds = DistilBERTDataset(
        splits.train,
        tokenizer,
        label_encoder,
        label_field=label_field,
        max_length=max_length,
    )
    val_ds = DistilBERTDataset(
        splits.validation,
        tokenizer,
        label_encoder,
        label_field=label_field,
        max_length=max_length,
    )
    test_ds = DistilBERTDataset(
        splits.test,
        tokenizer,
        label_encoder,
        label_field=label_field,
        max_length=max_length,
    )

    return DistilBERTDataLoaders(
        train_loader=DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
        ),
        val_loader=DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
        ),
        test_loader=DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collator,
        ),
        tokenizer=tokenizer,
    )
