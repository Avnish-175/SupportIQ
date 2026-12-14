import random
from collections import defaultdict
from dataclasses import dataclass

from ml.datasets.schema import UnifiedTicketRecord


@dataclass(frozen=True)
class DatasetSplits:
    """Reproducible train, validation, and test splits."""

    train: list[UnifiedTicketRecord]
    validation: list[UnifiedTicketRecord]
    test: list[UnifiedTicketRecord]


def stratified_split(
    records: list[UnifiedTicketRecord],
    stratify_by: str = "department_label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """Create reproducible stratified train/validation/test splits."""
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0.")

    rng = random.Random(seed)
    buckets: dict[str, list[UnifiedTicketRecord]] = defaultdict(list)
    for record in records:
        key = getattr(record, stratify_by, None) or "__missing__"
        buckets[str(key)].append(record)

    train: list[UnifiedTicketRecord] = []
    validation: list[UnifiedTicketRecord] = []
    test: list[UnifiedTicketRecord] = []

    for key in sorted(buckets.keys()):
        group = list(buckets[key])
        rng.shuffle(group)
        n = len(group)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train.extend(group[:n_train])
        validation.extend(group[n_train : n_train + n_val])
        test.extend(group[n_train + n_val :])

    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)

    return DatasetSplits(train=train, validation=validation, test=test)
