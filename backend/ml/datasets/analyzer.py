from collections import Counter
from typing import Any

from ml.datasets.schema import UnifiedTicketRecord
from ml.datasets.splitter import DatasetSplits


def _count_field(records: list[UnifiedTicketRecord], field: str) -> dict[str, int]:
    counter = Counter(getattr(r, field) for r in records if getattr(r, field) is not None)
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def generate_dataset_report(
    records: list[UnifiedTicketRecord],
    splits: DatasetSplits | None = None,
    dedup_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate a structured summary report for dataset composition and splits."""
    total = len(records)
    intent_dist = _count_field(records, "intent_label")
    dept_dist = _count_field(records, "department_label")

    missing_stats = {
        "intent_label": sum(1 for r in records if r.intent_label is None),
        "department_label": sum(1 for r in records if r.department_label is None),
        "urgency_label": sum(1 for r in records if r.urgency_label is None),
        "sentiment_label": sum(1 for r in records if r.sentiment_label is None),
    }

    report: dict[str, Any] = {
        "total_records": total,
        "records_per_dataset": _count_field(records, "source_dataset"),
        "num_classes": {
            "intent_label": len(intent_dist),
            "department_label": len(dept_dist),
        },
        "class_distribution": {
            "intent_label": intent_dist,
            "department_label": dept_dist,
        },
        "missing_label_stats": missing_stats,
        "duplicate_stats": dedup_stats or {},
    }

    if splits is not None:
        report["split_distribution"] = {
            "train": {
                "count": len(splits.train),
                "department_distribution": _count_field(splits.train, "department_label"),
            },
            "validation": {
                "count": len(splits.validation),
                "department_distribution": _count_field(
                    splits.validation, "department_label"
                ),
            },
            "test": {
                "count": len(splits.test),
                "department_distribution": _count_field(splits.test, "department_label"),
            },
        }

    return report
