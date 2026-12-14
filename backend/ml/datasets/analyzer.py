from collections import Counter
from typing import Any

from ml.datasets.schema import UnifiedTicketRecord
from ml.datasets.splitter import DatasetSplits

LABEL_FIELDS = (
    "intent_label",
    "department_label",
    "urgency_label",
    "sentiment_label",
)


def _count_field(records: list[UnifiedTicketRecord], field: str) -> dict[str, int]:
    counter = Counter(
        str(getattr(record, field))
        for record in records
        if getattr(record, field) is not None
    )
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def _label_statistics(records: list[UnifiedTicketRecord]) -> dict[str, Any]:
    total = len(records)
    missing = {
        field: sum(1 for record in records if getattr(record, field) is None)
        for field in LABEL_FIELDS
    }
    distributions = {
        field: _count_field(records, field) for field in LABEL_FIELDS
    }
    return {
        "num_classes": {field: len(distributions[field]) for field in LABEL_FIELDS},
        "class_distribution": distributions,
        "missing_label_stats": missing,
        "missing_label_percent": {
            field: round((count / total) * 100, 2) if total else 0.0
            for field, count in missing.items()
        },
    }


def generate_dataset_report(
    records: list[UnifiedTicketRecord],
    splits: DatasetSplits | None = None,
    dedup_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate a structured summary report for dataset composition and splits."""
    report: dict[str, Any] = {
        "total_records": len(records),
        "records_per_dataset": _count_field(records, "source_dataset"),
        **_label_statistics(records),
        "duplicate_stats": dedup_stats or {},
    }

    if splits is not None:
        split_records = {
            "train": splits.train,
            "validation": splits.validation,
            "test": splits.test,
        }
        report["split_distribution"] = {
            name: {
                "count": len(split_records[name]),
                **_label_statistics(split_records[name]),
            }
            for name in ("train", "validation", "test")
        }

    return report
