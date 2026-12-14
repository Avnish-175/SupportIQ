from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader

from ml.datasets.analyzer import generate_dataset_report
from ml.datasets.loaders import Banking77Loader, BitextSupportLoader
from ml.datasets.schema import UnifiedTicketRecord
from ml.datasets.splitter import DatasetSplits, stratified_split
from ml.datasets.ticket_dataset import (
    TicketClassificationDataset,
    create_ticket_dataloader,
)
from ml.preprocessing.cleaner import clean_and_deduplicate
from ml.preprocessing.vocab import LabelEncoder, Vocabulary


@dataclass(frozen=True)
class PreparedDataPipeline:
    """Complete leakage-free dataset pipeline ready for training and evaluation."""

    train_loader: DataLoader[dict[str, Any]]
    val_loader: DataLoader[dict[str, Any]]
    test_loader: DataLoader[dict[str, Any]]
    vocab: Vocabulary
    label_encoder: LabelEncoder
    splits: DatasetSplits
    report: dict[str, Any]


def load_selected_datasets(sources: tuple[str, ...] = ("banking77", "bitext")) -> list[UnifiedTicketRecord]:
    """Load requested datasets using Phase 4 loaders."""
    records: list[UnifiedTicketRecord] = []
    if "banking77" in sources:
        records.extend(Banking77Loader().load(split="train"))
    if "bitext" in sources:
        records.extend(BitextSupportLoader().load(split="train"))
    return records


def prepare_ticket_datasets(
    *,
    sources: tuple[str, ...] = ("banking77", "bitext"),
    label_field: str = "intent_label",
    batch_size: int = 8,
    max_length: int = 128,
    min_freq: int = 2,
    seed: int = 42,
) -> PreparedDataPipeline:
    """Load, clean, split, and vectorize datasets without validation/test leakage."""
    raw_records = load_selected_datasets(sources=sources)
    cleaned_records, dedup_stats = clean_and_deduplicate(raw_records)

    labeled_records = [
        r for r in cleaned_records if getattr(r, label_field, None) is not None
    ]

    splits = stratified_split(
        labeled_records,
        stratify_by=label_field,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )

    # Fit Vocabulary and LabelEncoder strictly on training data only
    vocab = Vocabulary.build_from_texts(
        (r.ticket_text for r in splits.train),
        min_freq=min_freq,
    )
    train_labels = [
        str(getattr(r, label_field))
        for r in splits.train
        if getattr(r, label_field, None) is not None
    ]
    label_encoder = LabelEncoder.fit(train_labels)

    known_labels = set(label_encoder.label_to_idx.keys())
    val_records = [
        r for r in splits.validation if getattr(r, label_field, None) in known_labels
    ]
    test_records = [
        r for r in splits.test if getattr(r, label_field, None) in known_labels
    ]

    train_ds = TicketClassificationDataset(
        splits.train, vocab, label_encoder, label_field=label_field, max_length=max_length
    )
    val_ds = TicketClassificationDataset(
        val_records, vocab, label_encoder, label_field=label_field, max_length=max_length
    )
    test_ds = TicketClassificationDataset(
        test_records, vocab, label_encoder, label_field=label_field, max_length=max_length
    )

    train_loader = create_ticket_dataloader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = create_ticket_dataloader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = create_ticket_dataloader(test_ds, batch_size=batch_size, shuffle=False)

    report = generate_dataset_report(
        labeled_records, splits=splits, dedup_stats=dedup_stats
    )

    return PreparedDataPipeline(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        vocab=vocab,
        label_encoder=label_encoder,
        splits=splits,
        report=report,
    )
