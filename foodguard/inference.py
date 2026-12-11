"""Checkpoint loading and single-image prediction."""

import time
from pathlib import Path

import torch
from PIL import Image

from foodguard.checkpoints import load_model_from_checkpoint
from foodguard.config import (
    FRESHNESS_CLASSES,
    FRUIT_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    parse_model_name,
)
from foodguard.device import get_device
from foodguard.models import MultiTaskClassifier, build_model
from foodguard.preprocessing import build_preprocess_transforms, decode_to_rgb
from foodguard.produce_labels import load_label_mapping, produce_class_names, freshness_class_names


DEFAULT_CHECKPOINT = Path("outputs/experiments/efficientnet_b0/best.pt")


def load_checkpoint(
    path: Path,
    device: torch.device | None = None,
) -> tuple[MultiTaskClassifier, dict[str, object], torch.device]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' was not found.")
    selected = device or get_device()
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload or "model_name" not in payload:
        raise ValueError(f"Checkpoint '{checkpoint_path}' is missing model weights.")
    if int(payload.get("format", 0)) >= 2:
        return load_model_from_checkpoint(checkpoint_path, device=selected)
    model_name = parse_model_name(str(payload["model_name"]))
    dropout = float(payload.get("dropout", 0.3))
    model = build_model(model_name, pretrained=False, dropout=dropout)
    model.load_state_dict(payload["state_dict"])
    model.to(selected)
    model.eval()
    return model, payload, selected


def resolve_class_names(payload: dict[str, object]) -> tuple[list[str], list[str]]:
    if payload.get("produce_classes"):
        produce = [str(name) for name in payload["produce_classes"]]  # type: ignore[arg-type]
    else:
        produce = list(produce_class_names(load_label_mapping()))
    if payload.get("freshness_classes"):
        fresh = [str(name) for name in payload["freshness_classes"]]  # type: ignore[arg-type]
    else:
        fresh = list(freshness_class_names(load_label_mapping()))
    return produce, fresh


def _validate_logits(
    produce_logits: torch.Tensor,
    freshness_logits: torch.Tensor,
    num_produce: int,
    num_freshness: int,
) -> None:
    if produce_logits.dim() != 2 or produce_logits.size(0) != 1:
        raise ValueError(f"Unexpected produce_logits shape {tuple(produce_logits.shape)}.")
    if freshness_logits.dim() != 2 or freshness_logits.size(0) != 1:
        raise ValueError(f"Unexpected freshness_logits shape {tuple(freshness_logits.shape)}.")
    if produce_logits.size(1) != num_produce:
        raise ValueError(
            f"produce_logits width {produce_logits.size(1)} does not match {num_produce} produce classes."
        )
    if freshness_logits.size(1) != num_freshness:
        raise ValueError(
            f"freshness_logits width {freshness_logits.size(1)} does not match {num_freshness} freshness classes."
        )
    combined = torch.cat([produce_logits, freshness_logits], dim=1)
    if not torch.isfinite(combined).all():
        raise ValueError("Model returned non-finite logits (NaN or Inf).")


def _top_k(class_names: list[str], probabilities: torch.Tensor, k: int) -> list[tuple[str, float]]:
    values, indices = torch.topk(probabilities, k=min(k, len(class_names)))
    return [(class_names[int(index)], float(values[i])) for i, index in enumerate(indices.tolist())]


def predict_image(
    model: MultiTaskClassifier,
    image: Image.Image,
    payload: dict[str, object],
    device: torch.device,
    *,
    produce_top_k: int = 3,
) -> dict[str, object]:
    image_size = int(payload.get("image_size", IMAGE_SIZE))
    mean_tuple = payload.get("mean", IMAGENET_MEAN)
    std_tuple = payload.get("std", IMAGENET_STD)
    mean = tuple(mean_tuple) if isinstance(mean_tuple, (list, tuple)) else IMAGENET_MEAN
    std = tuple(std_tuple) if isinstance(std_tuple, (list, tuple)) else IMAGENET_STD
    produce_classes, freshness_classes = resolve_class_names(payload)
    transform = build_preprocess_transforms(
        "test",
        image_size=image_size,
        mean=mean,
        std=std,
        augment=False,
    )
    rgb = decode_to_rgb(image)
    tensor = transform(rgb).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        outputs = model(tensor)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - started) * 1000

    produce_logits = outputs.get("produce_logits", outputs["fruit"])
    freshness_logits = outputs.get("freshness_logits", outputs["freshness"])
    _validate_logits(
        produce_logits,
        freshness_logits,
        len(produce_classes),
        len(freshness_classes),
    )
    produce_probabilities = torch.softmax(produce_logits, dim=1)[0]
    freshness_probabilities = torch.softmax(freshness_logits, dim=1)[0]
    produce_index = int(produce_probabilities.argmax().item())
    freshness_index = int(freshness_probabilities.argmax().item())
    produce_result = _task_result(produce_classes, produce_probabilities, produce_index)
    freshness_result = _task_result(freshness_classes, freshness_probabilities, freshness_index)
    produce_result["top_k"] = _top_k(produce_classes, produce_probabilities, produce_top_k)
    return {
        "produce": produce_result,
        "freshness": freshness_result,
        "fruit": produce_result,
        "inference_ms": elapsed_ms,
    }


def measure_inference_ms(
    model: MultiTaskClassifier,
    device: torch.device,
    image_size: int = IMAGE_SIZE,
    iterations: int = 30,
    warmup: int = 10,
) -> float:
    """Mean latency of one 224×224 image, which matches a single upload."""
    model.eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    with torch.inference_mode():
        for _ in range(warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iterations):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - started) * 1000 / iterations


def _task_result(class_names: list[str], probabilities: torch.Tensor, index: int) -> dict[str, object]:
    values = probabilities.detach().cpu().tolist()
    mapping = {class_names[item]: float(values[item]) for item in range(len(class_names))}
    return {
        "label": class_names[index],
        "confidence": float(values[index]),
        "probabilities": mapping,
    }
