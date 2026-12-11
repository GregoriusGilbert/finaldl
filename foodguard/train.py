"""Train one multi-task model and keep the checkpoint with the best validation F1."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.optim import Adam
from torch.utils.data import DataLoader
from tqdm import tqdm

from foodguard.config import (
    FRESHNESS_CLASSES,
    FRUIT_CLASSES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    TrainConfig,
    parse_model_name,
)
from foodguard.data import FruitDataset, build_transforms, create_split, load_split, make_loader
from foodguard.device import get_device, set_seed
from foodguard.metrics import classification_scores, mean_f1, save_training_curves
from foodguard.models import build_model, count_parameters, multitask_loss
from foodguard.training_engine import fit_freshness44


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: Adam | None,
    device: torch.device,
    fruit_weight: float,
    freshness_weight: float,
    description: str,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_fruit_loss = 0.0
    total_freshness_loss = 0.0
    seen = 0
    fruit_true: list[int] = []
    fruit_pred: list[int] = []
    freshness_true: list[int] = []
    freshness_pred: list[int] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, fruit_targets, freshness_targets in tqdm(loader, desc=description, leave=False):
            images = images.to(device, non_blocking=device.type == "cuda")
            fruit_targets = fruit_targets.to(device, non_blocking=device.type == "cuda")
            freshness_targets = freshness_targets.to(device, non_blocking=device.type == "cuda")
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss, fruit_loss, freshness_loss = multitask_loss(
                outputs,
                fruit_targets,
                freshness_targets,
                fruit_weight,
                freshness_weight,
            )
            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            seen += batch_size
            total_loss += float(loss.item()) * batch_size
            total_fruit_loss += float(fruit_loss.item()) * batch_size
            total_freshness_loss += float(freshness_loss.item()) * batch_size
            fruit_true.extend(fruit_targets.detach().cpu().tolist())
            freshness_true.extend(freshness_targets.detach().cpu().tolist())
            fruit_pred.extend(outputs["fruit"].argmax(dim=1).detach().cpu().tolist())
            freshness_pred.extend(outputs["freshness"].argmax(dim=1).detach().cpu().tolist())

    if seen == 0:
        raise ValueError("A data split is empty, so training cannot continue.")
    fruit_scores = classification_scores(fruit_true, fruit_pred, FRUIT_CLASSES)
    freshness_scores = classification_scores(freshness_true, freshness_pred, FRESHNESS_CLASSES)
    return {
        "loss": total_loss / seen,
        "fruit_loss": total_fruit_loss / seen,
        "freshness_loss": total_freshness_loss / seen,
        "fruit_accuracy": float(fruit_scores["accuracy"]),
        "fruit_precision": float(fruit_scores["precision_macro"]),
        "fruit_recall": float(fruit_scores["recall_macro"]),
        "fruit_f1": float(fruit_scores["f1_macro"]),
        "freshness_accuracy": float(freshness_scores["accuracy"]),
        "freshness_precision": float(freshness_scores["precision_macro"]),
        "freshness_recall": float(freshness_scores["recall_macro"]),
        "freshness_f1": float(freshness_scores["f1_macro"]),
        "mean_f1": mean_f1(fruit_scores, freshness_scores),
    }


def fit(config: TrainConfig) -> dict[str, object]:
    if config.use_manifest_splits and Path(config.manifest_dir).is_dir():
        return fit_freshness44(config)
    if config.epochs < 1 or config.batch_size < 1:
        raise ValueError("Epochs and batch size must be at least 1.")
    if config.fruit_loss_weight <= 0 or config.freshness_loss_weight <= 0:
        raise ValueError("Both loss weights must be positive.")

    set_seed(config.seed)
    data_dir = Path(config.data_dir)
    split_path = Path(config.split_path)
    if not split_path.exists():
        result = create_split(data_dir, split_path, config.seed, check_images=True, force=False)
        print(result["table"])
        print(f"Created split at {split_path}")
    split_payload = load_split(split_path)
    recorded_data_dir = str(split_payload.get("data_dir", data_dir))
    if Path(recorded_data_dir).resolve() != Path(data_dir).resolve():
        print(f"Split was created from '{recorded_data_dir}'. This run reads images from '{data_dir}'.")
    split_seed = split_payload.get("seed")
    if split_seed != config.seed:
        print(
            f"Using existing split seed {split_seed}. "
            f"This run still uses training seed {config.seed} for initialization and augmentation."
        )

    device = get_device()
    print(f"Training {config.model_name} on {device}")
    if config.model_name == "custom_cnn" and config.pretrained:
        print("The custom CNN trains from scratch. ImageNet weights are not used.")
    use_pretrained = config.pretrained and config.model_name != "custom_cnn"
    model = build_model(config.model_name, pretrained=use_pretrained, dropout=config.dropout)
    model.to(device)
    total_parameters, trainable_parameters = count_parameters(model)
    learning_rate = config.resolved_learning_rate()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=config.weight_decay)

    samples = split_payload["samples"]
    loaders = {}
    for split_name in ("train", "val"):
        dataset = FruitDataset(
            data_dir,
            samples[split_name],
            build_transforms(split_name, image_size=config.image_size),
        )
        loaders[split_name] = make_loader(
            dataset,
            batch_size=config.batch_size,
            shuffle=split_name == "train",
            num_workers=config.num_workers,
            seed=config.seed,
        )

    run_dir = Path(config.output_dir) / config.model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    history_rows: list[dict[str, float | int]] = []
    best_score = -1.0
    best_epoch = 0
    best_metrics: dict[str, float] = {}
    epochs_without_improvement = 0
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        epoch_started = time.perf_counter()
        train_metrics = run_epoch(
            model,
            loaders["train"],
            optimizer,
            device,
            config.fruit_loss_weight,
            config.freshness_loss_weight,
            f"train {epoch}",
        )
        val_metrics = run_epoch(
            model,
            loaders["val"],
            None,
            device,
            config.fruit_loss_weight,
            config.freshness_loss_weight,
            f"val {epoch}",
        )
        epoch_seconds = time.perf_counter() - epoch_started
        row: dict[str, float | int] = {
            "epoch": epoch,
            "learning_rate": learning_rate,
            "epoch_seconds": epoch_seconds,
        }
        for prefix, metrics in (("train", train_metrics), ("val", val_metrics)):
            for key, value in metrics.items():
                row[f"{prefix}_{key}"] = value
        history_rows.append(row)
        print(
            f"Epoch {epoch:02d}  loss {train_metrics['loss']:.4f}/{val_metrics['loss']:.4f}  "
            f"fruit F1 {val_metrics['fruit_f1']:.4f}  freshness F1 {val_metrics['freshness_f1']:.4f}  "
            f"mean F1 {val_metrics['mean_f1']:.4f}"
        )

        _save_checkpoint(run_dir / "last.pt", model, config, device)
        if val_metrics["mean_f1"] > best_score:
            best_score = val_metrics["mean_f1"]
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0
            _save_checkpoint(run_dir / "best.pt", model, config, device)
        else:
            epochs_without_improvement += 1
            if config.patience > 0 and epochs_without_improvement >= config.patience:
                print(f"Stopped early at epoch {epoch}. Best validation mean F1 was epoch {best_epoch}.")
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
        "split_seed": split_seed,
        "config": config.to_dict(),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"Best epoch {best_epoch} with validation mean F1 {best_score:.4f}. "
        f"Training took {training_seconds:.1f}s. Checkpoint: {run_dir / 'best.pt'}"
    )
    return summary


def _save_checkpoint(path: Path, model: torch.nn.Module, config: TrainConfig, device: torch.device) -> None:
    payload = {
        "format": 1,
        "model_name": config.model_name,
        "state_dict": model.state_dict(),
        "dropout": config.dropout,
        "image_size": config.image_size,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "fruit_classes": list(FRUIT_CLASSES),
        "freshness_classes": list(FRESHNESS_CLASSES),
        "data_dir": str(Path(config.data_dir)),
        "split_path": str(Path(config.split_path)),
        "config": config.to_dict(),
        "device_trained_on": str(device),
    }
    torch.save(payload, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a FoodGuard multi-task model.")
    parser.add_argument("--model", required=True, choices=["custom_cnn", "resnet18", "efficientnet_b0"])
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--split-path", type=Path, default=Path("data/splits/split.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--fruit-loss-weight", type=float, default=1.0)
    parser.add_argument("--freshness-loss-weight", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience. Use 0 to disable.")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/splits/freshness44"))
    parser.add_argument("--legacy-split", action="store_true", help="Use legacy JSON split instead of CSV manifests.")
    args = parser.parse_args()
    config = TrainConfig(
        model_name=parse_model_name(args.model),
        data_dir=args.data_dir,
        split_path=args.split_path,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        fruit_loss_weight=args.fruit_loss_weight,
        freshness_loss_weight=args.freshness_loss_weight,
        dropout=args.dropout,
        pretrained=args.pretrained,
        patience=args.patience,
        manifest_dir=args.manifest_dir,
        use_manifest_splits=not args.legacy_split,
    )
    try:
        fit(config)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
