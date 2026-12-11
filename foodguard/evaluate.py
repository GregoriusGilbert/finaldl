"""Evaluate a saved checkpoint on the held-out split."""

import argparse
import json
import time
from pathlib import Path

import torch

from foodguard.config import FRESHNESS_CLASSES, FRUIT_CLASSES, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD
from foodguard.data import FruitDataset, build_transforms, load_split, make_loader
from foodguard.inference import load_checkpoint, measure_inference_ms
from foodguard.metrics import classification_scores, mean_f1, report_text, save_confusion_matrix
from foodguard.models import count_parameters


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    split_name: str,
    batch_size: int,
    num_workers: int,
    data_dir: Path | None,
    split_path: Path | None,
) -> dict[str, object]:
    model, payload, device = load_checkpoint(checkpoint_path)
    resolved_split = Path(split_path or payload.get("split_path", "data/splits/split.json"))
    split_payload = load_split(resolved_split)
    resolved_data = Path(data_dir or split_payload.get("data_dir") or payload.get("data_dir", "data/raw"))
    samples = split_payload["samples"][split_name]
    if not samples:
        raise ValueError(f"The {split_name} split has no images.")

    image_size = int(payload.get("image_size", IMAGE_SIZE))
    # Score every split with the same deterministic transform used at inference.
    dataset = FruitDataset(
        resolved_data,
        samples,
        build_transforms(
            "test",
            image_size=image_size,
            mean=tuple(payload.get("mean", IMAGENET_MEAN)),
            std=tuple(payload.get("std", IMAGENET_STD)),
        ),
    )
    loader = make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, seed=0)

    fruit_true: list[int] = []
    fruit_pred: list[int] = []
    freshness_true: list[int] = []
    freshness_pred: list[int] = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for images, fruit_targets, freshness_targets in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            outputs = model(images)
            fruit_true.extend(fruit_targets.tolist())
            freshness_true.extend(freshness_targets.tolist())
            fruit_pred.extend(outputs["fruit"].argmax(dim=1).detach().cpu().tolist())
            freshness_pred.extend(outputs["freshness"].argmax(dim=1).detach().cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    fruit_names = list(payload.get("fruit_classes", FRUIT_CLASSES))
    freshness_names = list(payload.get("freshness_classes", FRESHNESS_CLASSES))
    fruit_scores = classification_scores(fruit_true, fruit_pred, fruit_names)
    freshness_scores = classification_scores(freshness_true, freshness_pred, freshness_names)
    parameters, trainable = count_parameters(model)
    summary_path = checkpoint_path.parent / "summary.json"
    training_seconds = None
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        training_seconds = summary.get("training_seconds")

    metrics = {
        "model_name": payload["model_name"],
        "checkpoint": str(checkpoint_path),
        "split": split_name,
        "images": len(samples),
        "parameters": parameters,
        "trainable_parameters": trainable,
        "training_seconds": training_seconds,
        "device": str(device),
        "batch_inference_ms_per_image": elapsed * 1000 / len(samples),
        "single_image_inference_ms": measure_inference_ms(model, device, image_size=image_size),
        "fruit": fruit_scores,
        "freshness": freshness_scores,
        "mean_f1": mean_f1(fruit_scores, freshness_scores),
    }
    output_dir = checkpoint_path.parent
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_confusion_matrix(
        fruit_true,
        fruit_pred,
        fruit_names,
        "Fruit confusion matrix",
        output_dir / "confusion_fruit.png",
    )
    save_confusion_matrix(
        freshness_true,
        freshness_pred,
        freshness_names,
        "Freshness confusion matrix",
        output_dir / "confusion_freshness.png",
    )
    report = (
        "Fruit\n"
        + report_text(fruit_true, fruit_pred, fruit_names)
        + "\nFreshness\n"
        + report_text(freshness_true, freshness_pred, freshness_names)
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    print(
        f"{payload['model_name']} {split_name}: "
        f"fruit acc {fruit_scores['accuracy']:.4f} F1 {fruit_scores['f1_macro']:.4f} | "
        f"freshness acc {freshness_scores['accuracy']:.4f} F1 {freshness_scores['f1_macro']:.4f} | "
        f"mean F1 {metrics['mean_f1']:.4f}"
    )
    print(f"Wrote {output_dir / 'metrics.json'}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FoodGuard checkpoints.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--all", action="store_true", help="Evaluate every outputs/*/best.pt checkpoint.")
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--split-path", type=Path)
    args = parser.parse_args()

    if args.all:
        checkpoints = sorted(path for path in args.outputs_dir.glob("*/best.pt") if path.is_file())
        if not checkpoints:
            raise SystemExit(f"No best.pt checkpoints found in '{args.outputs_dir}'.")
    elif args.checkpoint is not None:
        checkpoints = [args.checkpoint]
    else:
        raise SystemExit("Pass --checkpoint or --all.")

    try:
        for checkpoint in checkpoints:
            evaluate_checkpoint(
                checkpoint,
                split_name=args.split,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                data_dir=args.data_dir,
                split_path=args.split_path,
            )
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
