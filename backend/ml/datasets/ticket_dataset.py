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
        self.vocab = vocab
        self.label_encoder = label_encoder
        self.label_field = label_field
        self.max_length = max_length

        self.samples: list[UnifiedTicketRecord] = [
            record for record in records if getattr(record, label_field, None) is not None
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

    max_len = max(item["input_ids"].size(0) for item in batch)
    batch_size = len(batch)

    input_ids = torch.full(
        (batch_size, max_len), fill_value=pad_token_id, dtype=torch.long
    )
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    labels = torch.stack([item["label"] for item in batch])

    for row_idx, item in enumerate(batch):
        seq = item["input_ids"]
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
    """Create a PyTorch DataLoader with custom padding collation."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=lambda batch: collate_ticket_batch(
            batch, pad_token_id=dataset.vocab.pad_id
        ),
    )
