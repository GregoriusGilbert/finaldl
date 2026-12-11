"""Image decode and transforms for Freshness44 (224×224 RGB, letterbox)."""

from __future__ import annotations

from typing import Literal

from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

from foodguard.config import IMAGENET_MEAN, IMAGENET_STD, PAD_COLOR

SplitPhase = Literal["train", "validation", "test"]


class SquarePad:
    """Letterbox pad to square using the ImageNet-mean pad color."""

    def __init__(self, fill: tuple[int, int, int] = PAD_COLOR) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        if width == height:
            return image
        canvas = Image.new("RGB", (side, side), self.fill)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return canvas


def decode_to_rgb(image: Image.Image) -> Image.Image:
    """Decode PIL image to RGB per approved preprocessing policy."""
    image = ImageOps.exif_transpose(image)
    mode = image.mode
    if mode == "RGB":
        return image
    if mode == "L":
        return image.convert("RGB")
    if mode == "CMYK":
        return image.convert("RGB")
    if mode == "RGBA":
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        composite = Image.alpha_composite(background, image)
        return composite.convert("RGB")
    return image.convert("RGB")


def load_rgb_path(path) -> Image.Image:
    from pathlib import Path

    file_path = Path(path)
    try:
        with Image.open(file_path) as image:
            rgb = decode_to_rgb(image)
            rgb.load()
            return rgb
    except (UnidentifiedImageError, OSError) as exc:
        raise OSError(f"Could not decode image '{file_path}'.") from exc


def build_preprocess_transforms(
    split: SplitPhase,
    *,
    image_size: int = 224,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    augment: bool | None = None,
) -> transforms.Compose:
    """Training may augment; validation and test are deterministic."""
    if augment is None:
        augment = split == "train"
    geometry: list[object] = [SquarePad(), transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BILINEAR)]
    if augment:
        geometry.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
                transforms.RandomResizedCrop(
                    image_size,
                    scale=(0.9, 1.0),
                    ratio=(0.95, 1.05),
                    interpolation=transforms.InterpolationMode.BILINEAR,
                ),
            ]
        )
    geometry.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(geometry)