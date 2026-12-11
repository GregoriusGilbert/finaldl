"""Shared multi-task classifier and the three backbones compared in the study."""

from typing import Never, NoReturn

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, ResNet18_Weights, efficientnet_b0, resnet18

from foodguard.config import FRESHNESS_CLASSES, FRUIT_CLASSES, ModelName
from foodguard.produce_labels import NUM_FRESHNESS, NUM_PRODUCE

CUSTOM_CNN_FEATURES = 256


class ConvStage(nn.Module):
    """One 3×3 convolution, batch norm, ReLU, and 2×2 max pool."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.block(images)


class CustomCNN(nn.Module):
    """Small from-scratch baseline. Four stages reduce 224×224 to a 256-d vector."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvStage(3, 32),
            ConvStage(32, 64),
            ConvStage(64, 128),
            ConvStage(128, CUSTOM_CNN_FEATURES),
            nn.AdaptiveAvgPool2d(1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        pooled = self.features(images)
        return torch.flatten(pooled, 1)


class MultiTaskClassifier(nn.Module):
    """Shared backbone with one linear head per task."""

    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_produce: int,
        num_freshness: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.num_produce = num_produce
        self.num_freshness = num_freshness
        self.produce_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_produce),
        )
        self.freshness_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_freshness),
        )
        # Legacy attribute names used by older tests/docs.
        self.fruit_head = self.produce_head

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(images)
        if features.ndim > 2:
            features = torch.flatten(features, 1)
        produce_logits = self.produce_head(features)
        freshness_logits = self.freshness_head(features)
        return {
            "produce_logits": produce_logits,
            "freshness_logits": freshness_logits,
            # Backward compatibility for Streamlit and legacy call sites.
            "fruit": produce_logits,
            "freshness": freshness_logits,
        }


def _load_resnet18(pretrained: bool) -> tuple[nn.Module, int]:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    try:
        backbone = resnet18(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not load ImageNet weights for ResNet18. "
            "Check the network connection, or train from scratch with --no-pretrained."
        ) from exc
    feature_dim = backbone.fc.in_features
    backbone.fc = nn.Identity()
    return backbone, feature_dim


def _load_efficientnet_b0(pretrained: bool) -> tuple[nn.Module, int]:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    try:
        backbone = efficientnet_b0(weights=weights)
    except Exception as exc:
        raise RuntimeError(
            "Could not load ImageNet weights for EfficientNet-B0. "
            "Check the network connection, or train from scratch with --no-pretrained."
        ) from exc
    feature_dim = backbone.classifier[1].in_features
    backbone.classifier = nn.Identity()
    return backbone, feature_dim


def build_model(
    name: ModelName,
    *,
    pretrained: bool = False,
    dropout: float = 0.3,
    num_produce: int = NUM_PRODUCE,
    num_freshness: int = NUM_FRESHNESS,
    num_fruits: int | None = None,
) -> MultiTaskClassifier:
    if num_fruits is not None:
        num_produce = num_fruits
    """Build one of the three study models. Pretrained weights apply only to the transfer models."""
    if name == "custom_cnn":
        backbone: nn.Module = CustomCNN()
        feature_dim = CUSTOM_CNN_FEATURES
    elif name == "resnet18":
        backbone, feature_dim = _load_resnet18(pretrained)
    elif name == "efficientnet_b0":
        backbone, feature_dim = _load_efficientnet_b0(pretrained)
    else:
        _unexpected_model(name)
    return MultiTaskClassifier(
        backbone=backbone,
        feature_dim=feature_dim,
        num_produce=num_produce,
        num_freshness=num_freshness,
        dropout=dropout,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def multitask_loss(
    outputs: dict[str, torch.Tensor],
    fruit_targets: torch.Tensor,
    freshness_targets: torch.Tensor,
    fruit_weight: float,
    freshness_weight: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy unweighted loss; prefers produce_logits when present."""
    from foodguard.losses import multitask_loss as weighted_loss

    return weighted_loss(
        outputs,
        fruit_targets,
        freshness_targets,
        produce_weight=fruit_weight,
        freshness_weight=freshness_weight,
    )


def _unexpected_model(name: Never) -> NoReturn:
    raise AssertionError(f"Unhandled model: {name}")
