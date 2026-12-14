import argparse
import json
from pathlib import Path

from ml.training.orchestrator import OrchestratedRunConfig, run_controlled_training

ALL_ARCHITECTURES = ("baseline", "custom_transformer", "distilbert", "distilbert_lora")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SupportIQ Controlled Training & Benchmarking Launcher"
    )
    parser.add_argument(
        "--run-id",
        required=True,
        help="Unique run identifier (fails if directory already exists).",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=["all"],
        choices=[*ALL_ARCHITECTURES, "all"],
        help="Architectures to train sequentially (default: all).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["banking77", "bitext"],
        choices=["banking77", "bitext"],
        help="Dataset sources to load.",
    )
    parser.add_argument(
        "--label-field",
        default="intent_label",
        choices=["intent_label", "department_label"],
        help="Target label field (default: intent_label).",
    )
    parser.add_argument("--batch-size-custom", type=int, default=8)
    parser.add_argument("--batch-size-hf", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs-custom", type=int, default=10)
    parser.add_argument("--epochs-hf", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device preference (default: auto).",
    )
    parser.add_argument(
        "--base-artifact-dir",
        default="ml/checkpoints/runs",
        help="Base directory for versioned run artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    architectures = (
        ALL_ARCHITECTURES
        if "all" in args.architectures
        else tuple(dict.fromkeys(args.architectures))
    )

    config = OrchestratedRunConfig(
        run_id=args.run_id,
        architectures=architectures,
        sources=tuple(dict.fromkeys(args.sources)),
        label_field=args.label_field,
        seed=args.seed,
        max_length=args.max_length,
        batch_size_custom=args.batch_size_custom,
        batch_size_hf=args.batch_size_hf,
        gradient_accumulation_steps=args.grad_accum,
        num_epochs_custom=args.epochs_custom,
        num_epochs_hf=args.epochs_hf,
        patience=args.patience,
        device_preference=args.device,
        base_artifact_dir=args.base_artifact_dir,
    )

    output_dir = Path(config.base_artifact_dir).resolve() / config.run_id
    summary = {
        "run_id": config.run_id,
        "architectures": list(config.architectures),
        "sources": list(config.sources),
        "label_field": config.label_field,
        "seed": config.seed,
        "max_length": config.max_length,
        "batch_size_custom": config.batch_size_custom,
        "batch_size_hf": config.batch_size_hf,
        "gradient_accumulation_steps": config.gradient_accumulation_steps,
        "epochs_custom": config.num_epochs_custom,
        "epochs_hf": config.num_epochs_hf,
        "patience": config.patience,
        "device_preference": config.device_preference,
        "output_dir": str(output_dir),
    }
    print("=== SupportIQ Training Run Configuration ===")
    print(json.dumps(summary, indent=2))

    report = run_controlled_training(config)
    print(f"=== Run {config.run_id} finished ===")
    failed = [
        arch for arch, entry in report["results"].items()
        if entry.get("status") != "completed"
    ]
    for arch, entry in report["results"].items():
        print(f" - {arch}: {entry.get('status')}")
    print(f"JSON report: {output_dir / 'comparison_report.json'}")
    print(f"Markdown report: {output_dir / 'comparison_report.md'}")
    if failed:
        print(f"Training run incomplete. Failed architectures: {', '.join(failed)}")
        raise SystemExit(1)
    print("All requested architectures completed successfully.")


if __name__ == "__main__":
    main()
