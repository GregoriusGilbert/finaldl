"""Reusable multi-task training loop for Freshness44 manifest splits."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from foodguard.checkpoints import save_checkpoint, write_run_metadata
from foodguard.config import TrainConfig
from foodguard.device import get_device, set_seed
from foodguard.losses import inverse_frequency_weights, multitask_loss
from foodguard.manifest_dataset import (
    build_manifest_dataloader,
    load_split_manifests,
    training_label_counts,
)
from foodguard.metrics import classification_scores, mean_f1, save_training_curves
from foodguard.models import build_model, count_parameters
from foodguard.preprocessing import build_preprocess_transforms
from foodguard.produce_labels import (
    freshness_class_names_lower,
    load_label_mapping,
    produce_class_names_lower,
)


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: Adam | None,
    produce_weight: float,
    freshness_weight: float,
    produce_class_weights: torch.Tensor | None,
    freshness_class_weights: torch.Tensor | None,
    produce_names: tuple[str, ...],
    freshness_names: tuple[str, ...],
    description: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_produce_loss = 0.0
    total_freshness_loss = 0.0
    seen = 0
    produce_true: list[int] = []
    produce_pred: list[int] = []
    freshness_true: list[int] = []
    freshness_pred: list[int] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in tqdm(loader, desc=description, leave=False):
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            produce_targets = batch["produce_label"].to(device, non_blocking=device.type == "cuda")
            freshness_targets = batch["freshness_label"].to(device, non_blocking=device.type == "cuda")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, produce_loss, freshness_loss = multitask_loss(
                outputs,
                produce_targets,
                freshness_targets,
                produce_weight=produce_weight,
                freshness_weight=freshness_weight,
                produce_class_weights=produce_class_weights,
                freshness_class_weights=freshness_class_weights,
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            seen += batch_size
            total_loss += float(loss.item()) * batch_size
            total_produce_loss += float(produce_loss.item()) * batch_size
            total_freshness_loss += float(freshness_loss.item()) * batch_size
            produce_true.extend(produce_targets.detach().cpu().tolist())
            freshness_true.extend(freshness_targets.detach().cpu().tolist())
            produce_pred.extend(outputs["produce_logits"].argmax(dim=1).detach().cpu().tolist())
            freshness_pred.extend(outputs["freshness_logits"].argmax(dim=1).detach().cpu().tolist())

    if seen == 0:
        raise ValueError("Empty dataloader.")
    produce_scores = classification_scores(produce_true, produce_pred, produce_names)
    freshness_scores = classification_scores(freshness_true, freshness_pred, freshness_names)
    return {
        "loss": total_loss / seen,
        "produce_loss": total_produce_loss / seen,
        "freshness_loss": total_freshness_loss / seen,
        "produce_accuracy": float(produce_scores["accuracy"]),
        "produce_precision": float(produce_scores["precision_macro"]),
        "produce_recall": float(produce_scores["recall_macro"]),
        "produce_f1": float(produce_scores["f1_macro"]),
        "freshness_accuracy": float(freshness_scores["accuracy"]),
        "freshness_precision": float(freshness_scores["precision_macro"]),
        "freshness_recall": float(freshness_scores["recall_macro"]),
        "freshness_f1": float(freshness_scores["f1_macro"]),
        "mean_f1": mean_f1(produce_scores, freshness_scores),
        "fruit_f1": float(produce_scores["f1_macro"]),
        "freshness_f1": float(freshness_scores["f1_macro"]),
    }


def fit_freshness44(config: TrainConfig, *, verify_manifest_paths: bool = True) -> dict[str, Any]:
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("Epochs and batch size must be at least 1.")
    set_seed(config.seed)
    project_root = Path(__file__).resolve().parents[1]
    mapping = load_label_mapping(str(config.label_mapping_path))
    splits = load_split_manifests(
        Path(config.manifest_dir),
        project_root,
        verify_paths=verify_manifest_paths,
    )
    produce_names = produce_class_names_lower(mapping)
    freshness_names = freshness_class_names_lower(mapping)

    device = get_device()
    use_pretrained = config.pretrained and config.model_name != "custom_cnn"
    model = build_model(config.model_name, pretrained=use_pretrained, dropout=config.dropout)
    model.to(device)
    total_parameters, trainable_parameters = count_parameters(model)

    produce_counts, freshness_counts = training_label_counts(splits["train"])
    produce_class_weights = inverse_frequency_weights(produce_counts, len(produce_names), device=device)
    freshness_class_weights = inverse_frequency_weights(freshness_counts, len(freshness_names), device=device)

    learning_rate = config.resolved_learning_rate()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=learning_rate / 100.0)

    loaders = {
        "train": build_manifest_dataloader(
            splits["train"],
            project_root=project_root,
            transform=build_preprocess_transforms("train", image_size=config.image_size, augment=config.augment_train),
            batch_size=config.batch_size,
            shuffle=True,
            num_workers=config.num_workers,
            seed=config.seed,
        ),
        "validation": build_manifest_dataloader(
            splits["validation"],
            project_root=project_root,
            transform=build_preprocess_transforms("validation", image_size=config.image_size, augment=False),
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            seed=config.seed,
        ),
    }

    run_dir = Path(config.output_dir) / config.model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(
        run_dir,
        {
            "model_name": config.model_name,
            "dataset_id": "siavash93/freshness44",
            "manifest_dir": str(config.manifest_dir),
            "label_mapping_path": str(config.label_mapping_path),
            "seed": config.seed,
            "class_weighting": "inverse_frequency_from_train_only",
            "preprocessing": "letterbox_224_imagenet_norm",
            "augment_train": config.augment_train,
        },
    )

    history_rows: list[dict[str, float | int]] = []
    best_score = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    started = time.perf_counter()
    peak_gpu_mb: float | None = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = _run_epoch(
            model,
            loaders["train"],
            device,
            optimizer=optimizer,
            produce_weight=config.fruit_loss_weight,
            freshness_weight=config.freshness_loss_weight,
            produce_class_weights=produce_class_weights,
            freshness_class_weights=freshness_class_weights,
            produce_names=produce_names,
            freshness_names=freshness_names,
            description=f"train {epoch}",
        )
        val_metrics = _run_epoch(
            model,
            loaders["validation"],
            device,
            optimizer=None,
            produce_weight=config.fruit_loss_weight,
            freshness_weight=config.freshness_loss_weight,
            produce_class_weights=produce_class_weights,
            freshness_class_weights=freshness_class_weights,
            produce_names=produce_names,
            freshness_names=freshness_names,
            description=f"val {epoch}",
        )
        scheduler.step()
        if device.type == "cuda":
            peak_gpu_mb = max(peak_gpu_mb or 0.0, torch.cuda.max_memory_allocated(device) / (1024**2))
        current_lr = float(optimizer.param_groups[0]["lr"])
        epoch_seconds = time.perf_counter() - epoch_started
        row: dict[str, float | int] = {
            "epoch": epoch,
            "learning_rate": current_lr,
            "epoch_seconds": epoch_seconds,
        }
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        history_rows.append(row)
        print(
            f"Epoch {epoch:02d}  lr {current_lr:.2e}  "
            f"val produce F1 {val_metrics['produce_f1']:.4f}  "
            f"val freshness F1 {val_metrics['freshness_f1']:.4f}  "
            f"val mean F1 {val_metrics['mean_f1']:.4f}"
        )

        save_checkpoint(
            run_dir / "last.pt",
            model=model,
            config=config,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_mean_f1=best_score if best_score >= 0 else None,
        )
        if val_metrics["mean_f1"] > best_score:
            best_score = val_metrics["mean_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0
            save_checkpoint(
                run_dir / "best.pt",
                model=model,
                config=config,
                device=device,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                best_val_mean_f1=best_score,
            )
        else:
            epochs_without_improvement += 1
            if config.patience > 0 and epochs_without_improvement >= config.patience:
                break

    training_seconds = time.perf_counter() - started
    history = pd.DataFrame(history_rows)
    history.to_csv(run_dir / "history.csv", index=False)
    save_training_curves(history, run_dir)
    summary = {
        "model_name": config.model_name,
        "parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "training_seconds": training_seconds,
        "best_epoch": best_epoch,
        "best_val_mean_f1": best_score,
        "best_validation": best_metrics,
        "epochs_ran": int(history["epoch"].iloc[-1]),
        "device": str(device),
        "config": config.to_dict(),
        "produce_class_weights": produce_class_weights.detach().cpu().tolist(),
        "freshness_class_weights": freshness_class_weights.detach().cpu().tolist(),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "early_stopped": int(history["epoch"].iloc[-1]) < config.epochs,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary