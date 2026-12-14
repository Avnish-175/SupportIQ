from dataclasses import dataclass, replace
from typing import Any

from torch.utils.data import DataLoader

from ml.datasets.analyzer import generate_dataset_report
from ml.datasets.loaders import Banking77Loader, BitextSupportLoader
from ml.datasets.schema import UnifiedTicketRecord
from ml.datasets.splitter import DatasetSplits, stratified_split
from ml.datasets.ticket_dataset import TicketClassificationDataset, create_ticket_dataloader
from ml.preprocessing.cleaner import clean_and_deduplicate
from ml.preprocessing.vocab import LabelEncoder, Vocabulary


SUPPORTED_SOURCES = {"banking77", "bitext"}
SUPPORTED_LABEL_FIELDS = {"intent_label", "department_label"}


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


def load_selected_datasets(
    sources: tuple[str, ...] = ("banking77", "bitext"),
) -> list[UnifiedTicketRecord]:
    """Load requested datasets using Phase 4 loaders."""
    if not sources:
        raise ValueError("At least one dataset source must be selected.")
    unknown = set(sources) - SUPPORTED_SOURCES
    if unknown:
        raise ValueError(f"Unsupported dataset source(s): {sorted(unknown)}.")
    if len(set(sources)) != len(sources):
        raise ValueError("Dataset sources must not contain duplicates.")

    records: list[UnifiedTicketRecord] = []
    if "banking77" in sources:
        records.extend(Banking77Loader().load(split="train"))
    if "bitext" in sources:
        records.extend(BitextSupportLoader().load(split="train"))
    if not records:
        raise ValueError("Selected dataset sources returned no records.")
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
    if label_field not in SUPPORTED_LABEL_FIELDS:
        raise ValueError(
            f"label_field must be one of {sorted(SUPPORTED_LABEL_FIELDS)}."
        )
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")
    if max_length < 1:
        raise ValueError("max_length must be >= 1.")
    if min_freq < 1:
        raise ValueError("min_freq must be >= 1.")

    raw_records = load_selected_datasets(sources=sources)
    cleaned_records, dedup_stats = clean_and_deduplicate(raw_records)

    # Intent names from independent datasets are not guaranteed to share a taxonomy.
    # Namespace intent labels when combining sources to prevent false class collisions.
    if label_field == "intent_label" and len(sources) > 1:
        cleaned_records = [
            replace(
                record,
                intent_label=f"{record.source_dataset}::{record.intent_label}"
                if record.intent_label
                else None,
            )
            for record in cleaned_records
        ]

    labeled_records = [
        record for record in cleaned_records
        if getattr(record, label_field, None) is not None
    ]
    if not labeled_records:
        raise ValueError(
            f"No records contain a usable {label_field!r} label after cleaning."
        )

    splits = stratified_split(
        labeled_records,
        stratify_by=label_field,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=seed,
    )
    if not splits.train or not splits.validation or not splits.test:
        raise ValueError(
            "The selected data is too small to produce non-empty train, validation, "
            "and test splits. Add data or select a larger dataset."
        )

    # Fit both encoders exclusively on training records.
    vocab = Vocabulary.build_from_texts(
        (record.ticket_text for record in splits.train),
        min_freq=min_freq,
    )
    train_labels = [str(getattr(record, label_field)) for record in splits.train]
    label_encoder = LabelEncoder.fit(train_labels)

    known_labels = set(label_encoder.label_to_idx)
    val_records = [
        record for record in splits.validation
        if getattr(record, label_field) in known_labels
    ]
    test_records = [
        record for record in splits.test
        if getattr(record, label_field) in known_labels
    ]
    if not val_records or not test_records:
        raise ValueError(
            "Validation or test split has no labels represented in training data; "
            "cannot perform reliable model selection/evaluation."
        )

    train_ds = TicketClassificationDataset(
        splits.train, vocab, label_encoder,
        label_field=label_field, max_length=max_length,
    )
    val_ds = TicketClassificationDataset(
        val_records, vocab, label_encoder,
        label_field=label_field, max_length=max_length,
    )
    test_ds = TicketClassificationDataset(
        test_records, vocab, label_encoder,
        label_field=label_field, max_length=max_length,
    )

    train_loader = create_ticket_dataloader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    val_loader = create_ticket_dataloader(
        val_ds, batch_size=batch_size, shuffle=False
    )
    test_loader = create_ticket_dataloader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    report = generate_dataset_report(
        labeled_records, splits=splits, dedup_stats=dedup_stats
    )
    report["label_field"] = label_field
    report["sources"] = list(sources)
    report["labels_namespaced_by_source"] = (
        label_field == "intent_label" and len(sources) > 1
    )
    report["encoded_split_counts"] = {
        "train": len(train_ds),
        "validation": len(val_ds),
        "test": len(test_ds),
    }

    return PreparedDataPipeline(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        vocab=vocab,
        label_encoder=label_encoder,
        splits=splits,
        report=report,
    )
