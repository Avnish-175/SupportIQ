from typing import Any


def select_best_model(comparison_report: dict[str, Any]) -> dict[str, Any]:
    """Select the best completed model from a comparison report using macro F1.

    Secondary tie-breakers: lower storage_size_bytes, then lower duration_seconds.
    Never activates any model automatically.
    """
    results: dict[str, Any] = comparison_report.get("results", {})
    candidates: list[tuple[str, dict[str, Any]]] = []

    for arch, entry in results.items():
        if entry.get("status") != "completed":
            continue
        test_metrics = entry.get("test_metrics")
        if not isinstance(test_metrics, dict) or "macro_f1" not in test_metrics:
            continue
        candidates.append((arch, entry))

    if not candidates:
        raise ValueError("No completed valid model runs found in comparison_report.")

    def _sort_key(item: tuple[str, dict[str, Any]]) -> tuple[float, float, float]:
        _arch, entry = item
        macro_f1 = float(entry["test_metrics"]["macro_f1"])
        size = float(entry.get("storage_size_bytes") or float("inf"))
        duration = float(entry.get("duration_seconds") or float("inf"))
        return (-macro_f1, size, duration)

    candidates.sort(key=_sort_key)
    best_arch, best_entry = candidates[0]
    tm = best_entry["test_metrics"]
    run_id = comparison_report.get("run_id", "unknown")

    return {
        "selected_architecture": best_arch,
        "macro_f1": tm["macro_f1"],
        "accuracy": tm["accuracy"],
        "weighted_f1": tm["weighted_f1"],
        "storage_size_bytes": best_entry.get("storage_size_bytes"),
        "duration_seconds": best_entry.get("duration_seconds"),
        "registration_payload": {
            "model_name": f"supportiq-{best_arch}",
            "architecture": best_arch,
            "version": str(run_id),
            "artifact_subpath": f"runs/{run_id}/{best_arch}",
            "label_field": comparison_report.get("label_field", "intent_label"),
        },
        "rationale": (
            f"Selected {best_arch} primarily for highest held-out macro F1 "
            f"({tm['macro_f1']:.4f}), with secondary consideration of storage size "
            f"and training duration. Eligible for manual admin registration."
        ),
    }
