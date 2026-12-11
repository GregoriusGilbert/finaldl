"""Classification metrics and the plots saved with each experiment."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)


def confusion_counts(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str] | tuple[str, ...],
) -> list[list[int]]:
    """Rows are actual classes and columns are predicted classes, in class-name order."""
    _validate_labels(y_true, y_pred, class_names)
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return [[int(value) for value in row] for row in matrix]


def aggregate_latency_ms(samples_ms: list[float]) -> dict[str, float | int]:
    """Summarize caller-supplied per-image latencies. This does not time a model."""
    if not samples_ms:
        raise ValueError("At least one latency sample is required.")
    if any(sample < 0 for sample in samples_ms):
        raise ValueError("Latency samples must be non-negative.")
    ordered = sorted(samples_ms)
    count = len(ordered)
    midpoint = count // 2
    if count % 2 == 1:
        median = float(ordered[midpoint])
    else:
        median = (float(ordered[midpoint - 1]) + float(ordered[midpoint])) / 2
    return {
        "count": count,
        "mean_ms": float(sum(samples_ms) / count),
        "median_ms": median,
        "min_ms": float(ordered[0]),
        "max_ms": float(ordered[-1]),
    }


def sum_epoch_seconds(epoch_seconds: list[float]) -> float:
    """Add recorded epoch durations. An empty list is 0 because no epoch was recorded."""
    if any(value < 0 for value in epoch_seconds):
        raise ValueError("Epoch durations must be non-negative.")
    return float(sum(epoch_seconds))


def classification_scores(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str] | tuple[str, ...],
) -> dict[str, object]:
    _validate_labels(y_true, y_pred, class_names)
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average=None,
        zero_division=0,
    )
    macro_precision, macro_recall, macro_f1, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    weighted_precision, weighted_recall, weighted_f1, _weighted_support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for index, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index]),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(macro_precision),
        "recall_macro": float(macro_recall),
        "f1_macro": float(macro_f1),
        "precision_weighted": float(weighted_precision),
        "recall_weighted": float(weighted_recall),
        "f1_weighted": float(weighted_f1),
        "per_class": per_class,
        "confusion_matrix": confusion_counts(y_true, y_pred, class_names),
    }


def _validate_labels(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str] | tuple[str, ...],
) -> None:
    if len(class_names) == 0:
        raise ValueError("At least one class name is required.")
    if len(y_true) == 0:
        raise ValueError("Predictions are empty.")
    if len(y_true) != len(y_pred):
        raise ValueError("True and predicted labels must have the same length.")
    limit = len(class_names)
    for value in [*y_true, *y_pred]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value >= limit:
            raise ValueError(f"Label {value} is outside 0..{limit - 1}.")


def mean_f1(fruit_scores: dict[str, object], freshness_scores: dict[str, object]) -> float:
    return (float(fruit_scores["f1_macro"]) + float(freshness_scores["f1_macro"])) / 2.0


def save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str] | tuple[str, ...],
    title: str,
    path: Path,
) -> None:
    labels = list(range(len(class_names)))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    figure, axis = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Greens",
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(title)
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def save_training_curves(history: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    loss_figure, loss_axis = plt.subplots(figsize=(8, 4.5))
    loss_axis.plot(history["epoch"], history["train_loss"], label="Train")
    loss_axis.plot(history["epoch"], history["val_loss"], label="Validation")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Combined loss")
    loss_axis.set_title("Training and validation loss")
    loss_axis.legend()
    loss_figure.tight_layout()
    loss_figure.savefig(output_dir / "loss_curve.png", dpi=150)
    plt.close(loss_figure)

    score_figure, score_axis = plt.subplots(figsize=(8, 4.5))
    score_axis.plot(history["epoch"], history["val_fruit_f1"], label="Fruit F1")
    score_axis.plot(history["epoch"], history["val_freshness_f1"], label="Freshness F1")
    score_axis.set_xlabel("Epoch")
    score_axis.set_ylabel("Macro F1")
    score_axis.set_title("Validation macro F1")
    score_axis.set_ylim(0, 1)
    score_axis.legend()
    score_figure.tight_layout()
    score_figure.savefig(output_dir / "f1_curve.png", dpi=150)
    plt.close(score_figure)


def report_text(y_true: list[int], y_pred: list[int], class_names: list[str] | tuple[str, ...]) -> str:
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=list(class_names),
        zero_division=0,
    )
