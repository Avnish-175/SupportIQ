import math
import re
from typing import Any


_SUPPORTED_ARCHITECTURES = {
    "baseline", "custom_transformer", "distilbert", "distilbert_lora"
}


def select_best_model(comparison_report: dict[str, Any]) -> dict[str, Any]:
    """Select by validation macro F1; expose test metrics only for final reporting.

    The held-out test set must never determine which model is selected.
    Secondary tie-breakers: lower artifact size, then shorter training duration.
    Never activates a model automatically.
    """
    if not isinstance(comparison_report, dict):
        raise ValueError("comparison_report must be a dictionary.")

    run_id = comparison_report.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_id
    ):
        raise ValueError("comparison_report must contain a safe run_id.")

    label_field = comparison_report.get("label_field", "intent_label")
    if label_field not in {"intent_label", "department_label"}:
        raise ValueError("Unsupported label_field in comparison_report.")

    results = comparison_report.get("results")
    if not isinstance(results, dict):
        raise ValueError("comparison_report.results must be a dictionary.")

    candidates: list[tuple[str, dict[str, Any]]] = []
    for arch, entry in results.items():
        if arch not in _SUPPORTED_ARCHITECTURES or not isinstance(entry, dict):
            continue
        if entry.get("status") != "completed":
            continue

        validation_f1 = entry.get("best_val_macro_f1")
        test_metrics = entry.get("test_metrics")
        if (
            isinstance(validation_f1, bool)
            or not isinstance(validation_f1, (int, float))
            or not math.isfinite(float(validation_f1))
            or not 0.0 <= float(validation_f1) <= 1.0
            or not isinstance(test_metrics, dict)
        ):
            continue

        test_f1 = test_metrics.get("macro_f1")
        accuracy = test_metrics.get("accuracy")
        weighted_f1 = test_metrics.get("weighted_f1")
        metric_values = (test_f1, accuracy, weighted_f1)
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
            for value in metric_values
        ):
            continue
        candidates.append((arch, entry))

    if not candidates:
        raise ValueError(
            "No completed model has valid validation and held-out test metrics."
        )

    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, float, float]:
        _arch, entry = item
        size = entry.get("storage_size_bytes")
        duration = entry.get("duration_seconds")
        size_key = float(size) if isinstance(size, (int, float)) and size >= 0 else math.inf
        duration_key = (
            float(duration)
            if isinstance(duration, (int, float))
            and math.isfinite(float(duration))
            and duration >= 0
            else math.inf
        )
        return (-float(entry["best_val_macro_f1"]), size_key, duration_key)

    candidates.sort(key=_sort_key)
    best_arch, best_entry = candidates[0]
    test_metrics = best_entry["test_metrics"]
    validation_f1 = float(best_entry["best_val_macro_f1"])

    return {
        "selected_architecture": best_arch,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": validation_f1,
        "test_metrics": {
            "macro_f1": test_metrics["macro_f1"],
            "accuracy": test_metrics["accuracy"],
            "weighted_f1": test_metrics["weighted_f1"],
        },
        "storage_size_bytes": best_entry.get("storage_size_bytes"),
        "duration_seconds": best_entry.get("duration_seconds"),
        "registration_payload": {
            "model_name": f"supportiq-{best_arch}",
            "architecture": best_arch,
            "version": run_id,
            "artifact_subpath": f"runs/{run_id}/{best_arch}",
            "label_field": label_field,
        },
        "rationale": (
            f"Selected {best_arch} using validation macro F1 "
            f"({validation_f1:.4f}); held-out test metrics are reported separately "
            "and were not used for model selection. Artifact size and training "
            "duration are secondary tie-breakers. Eligible for manual admin registration."
        ),
    }
