"""Build a comparison table from the metrics written by evaluation."""

import argparse
import json
from pathlib import Path

import pandas as pd


COLUMNS = [
    "model",
    "parameters",
    "training_seconds",
    "single_image_inference_ms",
    "fruit_accuracy",
    "fruit_precision",
    "fruit_recall",
    "fruit_f1",
    "freshness_accuracy",
    "freshness_precision",
    "freshness_recall",
    "freshness_f1",
    "mean_f1",
]


def load_rows(outputs_dir: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for metrics_path in sorted(outputs_dir.glob("*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        fruit = payload["fruit"]
        freshness = payload["freshness"]
        rows.append(
            {
                "model": payload["model_name"],
                "parameters": payload.get("parameters"),
                "training_seconds": payload.get("training_seconds"),
                "single_image_inference_ms": payload.get("single_image_inference_ms"),
                "fruit_accuracy": fruit["accuracy"],
                "fruit_precision": fruit["precision_macro"],
                "fruit_recall": fruit["recall_macro"],
                "fruit_f1": fruit["f1_macro"],
                "freshness_accuracy": freshness["accuracy"],
                "freshness_precision": freshness["precision_macro"],
                "freshness_recall": freshness["recall_macro"],
                "freshness_f1": freshness["f1_macro"],
                "mean_f1": payload["mean_f1"],
            }
        )
    return rows


def render_markdown(frame: pd.DataFrame) -> str:
    header = "| " + " | ".join(COLUMNS) + " |"
    separator = "| " + " | ".join("---" for _ in COLUMNS) + " |"
    lines = [
        "# FoodGuard model comparison",
        "",
        "Test-set scores use macro precision, recall, and F1. "
        "Mean F1 is the average of the fruit and freshness macro F1 scores. "
        "Inference time is the mean latency of one image on the device used for evaluation.",
        "",
        header,
        separator,
    ]
    for _, row in frame.iterrows():
        cells = [_format_cell(column, row[column]) for column in COLUMNS]
        lines.append("| " + " | ".join(cells) + " |")
    best_f1 = frame.loc[frame["mean_f1"].idxmax()]
    fastest = frame.loc[frame["single_image_inference_ms"].idxmin()]
    lines.extend(
        [
            "",
            f"Highest test mean F1: {best_f1['model']} ({float(best_f1['mean_f1']):.4f}).",
            f"Lowest single-image latency: {fastest['model']} ({float(fastest['single_image_inference_ms']):.2f} ms).",
            "",
            "Choose the deployed model from this table by weighing accuracy, generalization, and latency together. "
            "A higher F1 is not automatically the better product model when it is much slower or much larger.",
            "",
        ]
    )
    return "\n".join(lines)


def _format_cell(column: str, value: object) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    if column == "model":
        return str(value)
    if column == "parameters":
        return f"{int(value):,}"
    if column in {"training_seconds", "single_image_inference_ms"}:
        return f"{float(value):.2f}"
    return f"{float(value):.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare evaluated FoodGuard models.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    rows = load_rows(args.outputs_dir)
    if not rows:
        raise SystemExit(
            f"No metrics.json files found in '{args.outputs_dir}'. Run python -m foodguard.evaluate --all first."
        )
    frame = pd.DataFrame(rows, columns=COLUMNS).sort_values("mean_f1", ascending=False)
    destination = args.outputs_dir / "comparison"
    destination.mkdir(parents=True, exist_ok=True)
    frame.to_csv(destination / "comparison.csv", index=False)
    report = render_markdown(frame)
    (destination / "comparison.md").write_text(report, encoding="utf-8")
    print(report)
    print(f"Wrote {destination / 'comparison.csv'}")


if __name__ == "__main__":
    main()
