"""Multi-task cross-entropy with inverse-frequency class weights."""

from __future__ import annotations

from collections import Counter

import torch
import torch.nn.functional as F
from torch import Tensor


def inverse_frequency_weights(
    counts: Counter[int],
    num_classes: int,
    *,
    device: torch.device | None = None,
) -> Tensor:
    """Normalize inverse-frequency weights so the mean weight is 1."""
    if len(counts) == 0:
        raise ValueError("counts must be non-empty.")
    weights: list[float] = []
    for index in range(num_classes):
        support = counts.get(index, 0)
        if support <= 0:
            weights.append(0.0)
        else:
            weights.append(1.0 / float(support))
    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    positive = tensor[tensor > 0]
    if positive.numel() == 0:
        raise ValueError("No positive class supports for weighting.")
    tensor = torch.where(tensor > 0, tensor / positive.mean(), tensor)
    return tensor


def multitask_loss(
    outputs: dict[str, Tensor],
    produce_targets: Tensor,
    freshness_targets: Tensor,
    *,
    produce_weight: float = 1.0,
    freshness_weight: float = 1.0,
    produce_class_weights: Tensor | None = None,
    freshness_class_weights: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    produce_logits = outputs["produce_logits"]
    freshness_logits = outputs["freshness_logits"]
    if produce_logits.ndim != 2 or freshness_logits.ndim != 2:
        raise ValueError("Logits must be rank-2 tensors.")
    produce_loss = F.cross_entropy(produce_logits, produce_targets, weight=produce_class_weights)
    freshness_loss = F.cross_entropy(freshness_logits, freshness_targets, weight=freshness_class_weights)
    total = produce_weight * produce_loss + freshness_weight * freshness_loss
    if not torch.isfinite(total):
        raise ValueError("Loss is not finite.")
    return total, produce_loss, freshness_loss