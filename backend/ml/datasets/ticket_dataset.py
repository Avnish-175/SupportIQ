from dataclasses import fields
from functools import partial
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from ml.datasets.schema import UnifiedTicketRecord
from ml.preprocessing.vocab import LabelEncoder, Vocabulary


class TicketClassificationDataset(Dataset[dict[str, Any]]):
    """PyTorch Dataset backed by UnifiedTicketRecord without fabricating missing labels."""

    def __init__(
        self,
        records: list[UnifiedTicketRecord],
        vocab: Vocabulary,
        label_encoder: LabelEncoder,
        *,
        label_field: str = "intent_label",
        max_length: int = 128,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be >= 1.")
        if label_field not in {field.name for field in fields(UnifiedTicketRecord)}:
            raise ValueError(f"Unsupported label field: {label_field!r}.")
        if label_encoder.num_classes == 0:
            raise ValueError("label_encoder must contain at least one class.")

        self.vocab = vocab
        self.label_encoder = label_encoder
        self.label_field = label_field
        self.max_length = max_length

        self.samples: list[UnifiedTicketRecord] = [
            record
            for record in records
            if getattr(record, label_field, None) is not None
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.samples[index]
        token_ids = self.vocab.encode(record.ticket_text, max_length=self.max_length)
        if not token_ids:
            token_ids = [self.vocab.unk_id]

        raw_label = getattr(record, self.label_field)
        label_id = self.label_encoder.encode(str(raw_label))

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "label": torch.tensor(label_id, dtype=torch.long),
            "department_label": record.department_label,
            "original_label": record.original_label,
        }


def collate_ticket_batch(
    batch: list[dict[str, Any]], pad_token_id: int = 0
) -> dict[str, torch.Tensor]:
    """Pad variable-length token sequences in a batch and build attention masks."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    if pad_token_id < 0:
        raise ValueError("pad_token_id must be non-negative.")

    sequences = [item["input_ids"] for item in batch]
    if any(not isinstance(seq, torch.Tensor) or seq.ndim != 1 for seq in sequences):
        raise ValueError("Each input_ids value must be a one-dimensional tensor.")
    if any(seq.dtype != torch.long for seq in sequences):
        raise ValueError("input_ids tensors must use torch.long dtype.")

    max_len = max(seq.size(0) for seq in sequences)
    if max_len == 0:
        raise ValueError("Ticket sequences cannot all be empty.")

    batch_size = len(batch)
    input_ids = torch.full(
        (batch_size, max_len), fill_value=pad_token_id, dtype=torch.long
    )
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.stack([item["label"] for item in batch]).long()

    for row_idx, seq in enumerate(sequences):
        seq_len = seq.size(0)
        input_ids[row_idx, :seq_len] = seq
        attention_mask[row_idx, :seq_len] = 1

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def create_ticket_dataloader(
    dataset: TicketClassificationDataset,
    *,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader[dict[str, torch.Tensor]]:
    """Create a PyTorch DataLoader with a Windows-spawn-compatible collate function."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if num_workers < 0:
        raise ValueError("num_workers must be >= 0.")
    if len(dataset) == 0:
        raise ValueError("Cannot create a DataLoader from an empty ticket dataset.")

    collate_fn = partial(
        collate_ticket_batch,
        pad_token_id=dataset.vocab.pad_id,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
    )
