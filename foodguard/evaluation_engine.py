"""Evaluate a checkpoint on a Freshness44 manifest split (test/validation)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from foodguard.checkpoints import load_model_from_checkpoint
from foodguard.manifest_dataset import build_manifest_dataloader, load_manifest_csv, validate_manifest_against_label_mapping
from foodguard.metrics import classification_scores, mean_f1, save_confusion_matrix
from foodguard.models import count_parameters
from foodguard.preprocessing import build_preprocess_transforms
from foodguard.produce_labels import load_label_mapping, produce_class_names_lower, freshness_class_names_lower


def evaluate_manifest_checkpoint(
    checkpoint_path: Path,
    manifest_csv: Path,
    *,
    split_name: str,
    project_root: Path | None = None,
    batch_size: int = 32,
    num_workers: int = 0,
) -> dict[str, Any]:
    root = project_root or Path(__file__).resolve().parents[1]
    mapping = load_label_mapping()
    rows = load_manifest_csv(manifest_csv, expected_split=split_name)
    validate_manifest_against_label_mapping(rows, mapping)
    produce_names = produce_class_names_lower(mapping)
    freshness_names = freshness_class_names_lower(mapping)

    model, payload, device = load_model_from_checkpoint(checkpoint_path, device=None)
    image_size = int(payload.get("image_size", 224))
    loader = build_manifest_dataloader(
        rows,
        project_root=root,
        transform=build_preprocess_transforms("test", image_size=image_size, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=0,
    )

    produce_true: list[int] = []
    produce_pred: list[int] = []
    freshness_true: list[int] = []
    freshness_pred: list[int] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device)
            outputs = model(images)
            produce_true.extend(batch["produce_label"].tolist())
            freshness_true.extend(batch["freshness_label"].tolist())
            produce_pred.extend(outputs["produce_logits"].argmax(dim=1).cpu().tolist())
            freshness_pred.extend(outputs["freshness_logits"].argmax(dim=1).cpu().tolist())
    elapsed = time.perf_counter() - started

    produce_scores = classification_scores(produce_true, produce_pred, produce_names)
    freshness_scores = classification_scores(freshness_true, freshness_pred, freshness_names)
    total, trainable = count_parameters(model)
    metrics: dict[str, Any] = {
        "checkpoint": str(checkpoint_path),
        "manifest": str(manifest_csv),
        "split": split_name,
        "produce": produce_scores,
        "freshness": freshness_scores,
        "mean_f1": mean_f1(produce_scores, freshness_scores),
        "eval_seconds": elapsed,
        "parameters": total,
        "trainable_parameters": trainable,
        "samples": len(rows),
    }
    return metrics


def save_evaluation_report(metrics: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "evaluation.json"
    json_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    produce_names = list(metrics["produce"]["per_class"].keys())
    freshness_names = list(metrics["freshness"]["per_class"].keys())
    # Re-run would need raw preds for confusion — caller can extend when running CLI.
    return json_path