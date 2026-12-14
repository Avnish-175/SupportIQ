import random
from collections import defaultdict
from dataclasses import dataclass

from ml.datasets.schema import UnifiedTicketRecord
from ml.preprocessing.cleaner import normalize_text


@dataclass(frozen=True)
class DatasetSplits:
    """Reproducible train, validation, and test splits."""

    train: list[UnifiedTicketRecord]
    validation: list[UnifiedTicketRecord]
    test: list[UnifiedTicketRecord]


def _allocate_counts(
    size: int, ratios: tuple[float, float, float]
) -> tuple[int, int, int]:
    """Allocate a small class across splits while retaining training examples."""
    if size <= 0:
        return 0, 0, 0
    if size == 1:
        return 1, 0, 0
    if size == 2:
        return 1, 1, 0

    counts = [1, 1, 1]
    remaining = size - 3
    targets = [size * ratio for ratio in ratios]
    for _ in range(remaining):
        index = max(range(3), key=lambda i: (targets[i] - counts[i], -i))
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def stratified_split(
    records: list[UnifiedTicketRecord],
    stratify_by: str = "department_label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """Create reproducible stratified splits and reject exact-text leakage."""
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio <= 0 or ratio >= 1 for ratio in ratios):
        raise ValueError("Each split ratio must be greater than 0 and less than 1.")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    if not records:
        return DatasetSplits(train=[], validation=[], test=[])

    if not hasattr(records[0], stratify_by):
        raise ValueError(f"Unknown stratification field: {stratify_by}")
    if any(not hasattr(record, stratify_by) for record in records):
        raise ValueError(f"Not all records contain stratification field: {stratify_by}")

    # Fail closed if callers forgot the cleaning step: duplicate normalized
    # text must never be distributed across different evaluation splits.
    seen_texts: set[str] = set()
    for record in records:
        key = normalize_text(record.ticket_text).casefold()
        if key and key in seen_texts:
            raise ValueError(
                "Duplicate normalized ticket text found. Run clean_and_deduplicate "
                "before splitting to prevent data leakage."
            )
        if key:
            seen_texts.add(key)

    rng = random.Random(seed)
    buckets: dict[str, list[UnifiedTicketRecord]] = defaultdict(list)
    for record in records:
        key = getattr(record, stratify_by) or "__missing__"
        buckets[str(key)].append(record)

    train: list[UnifiedTicketRecord] = []
    validation: list[UnifiedTicketRecord] = []
    test: list[UnifiedTicketRecord] = []

    for key in sorted(buckets):
        group = list(buckets[key])
        rng.shuffle(group)
        n_train, n_val, n_test = _allocate_counts(len(group), ratios)
        train.extend(group[:n_train])
        validation.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val : n_train + n_val + n_test])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)

    return DatasetSplits(train=train, validation=validation, test=test)
