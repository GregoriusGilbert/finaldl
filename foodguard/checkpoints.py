"""Checkpoint save/load for multi-task training runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from foodguard.config import IMAGENET_MEAN, IMAGENET_STD, TrainConfig, parse_model_name
from foodguard.models import MultiTaskClassifier, build_model
from foodguard.produce_labels import load_label_mapping, produce_class_names, freshness_class_names


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    config: TrainConfig,
    device: torch.device,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    epoch: int | None = None,
    best_val_mean_f1: float | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    mapping = load_label_mapping()
    payload: dict[str, Any] = {
        "format": 2,
        "model_name": config.model_name,
        "state_dict": model.state_dict(),
        "dropout": config.dropout,
        "image_size": config.image_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "produce_classes": list(produce_class_names(mapping)),
        "freshness_classes": list(freshness_class_names(mapping)),
        "num_produce": len(produce_class_names(mapping)),
        "num_freshness": len(freshness_class_names(mapping)),
        "label_mapping_path": str(config.label_mapping_path),
        "manifest_dir": str(config.manifest_dir),
        "dataset_id": "siavash93/freshness44",
        "config": config.to_dict(),
        "device_trained_on": str(device),
        "epoch": epoch,
        "best_val_mean_f1": best_val_mean_f1,
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_model_from_checkpoint(
    path: Path,
    device: torch.device | None = None,
) -> tuple[MultiTaskClassifier, dict[str, Any], torch.device]:
    from foodguard.device import get_device

    checkpoint_path = Path(path)
    selected = device or get_device()
    payload = torch.load(checkpoint_path, map_location=selected, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError(f"Invalid checkpoint: {checkpoint_path}")
    model_name = parse_model_name(str(payload["model_name"]))
    num_produce = int(payload.get("num_produce", len(payload.get("produce_classes", [])) or 21))
    num_freshness = int(payload.get("num_freshness", 2))
    model = build_model(
        model_name,
        pretrained=False,
        dropout=float(payload.get("dropout", 0.3)),
        num_produce=num_produce,
        num_freshness=num_freshness,
    )
    model.load_state_dict(payload["state_dict"])
    model.to(selected)
    model.eval()
    return model, payload, selected


def write_run_metadata(run_dir: Path, metadata: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")