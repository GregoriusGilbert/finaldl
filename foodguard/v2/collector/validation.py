"""Decode and measure images. Low-resolution files are rejected and are not upscaled."""

from datetime import datetime, timezone
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError

from foodguard.v2.collector.config import (
    DEFAULT_MAX_PIXELS,
    MIN_HEIGHT,
    MIN_WIDTH,
    SUPPORTED_FORMATS,
)
from foodguard.v2.collector.models import ImageValidation


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _result(
    *,
    accepted: bool,
    reason: str,
    width: int,
    height: int,
    image_format: str,
    size: int,
    rgb_convertible: bool,
) -> ImageValidation:
    return ImageValidation(
        accepted=accepted,
        rejection_reason=reason,
        width=width,
        height=height,
        image_format=image_format,
        file_size_bytes=size,
        validated_at=_stamp(),
        rgb_convertible=rgb_convertible,
    )


def validate_image_bytes(
    payload: bytes,
    *,
    min_width: int = MIN_WIDTH,
    min_height: int = MIN_HEIGHT,
    max_bytes: int | None = None,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> ImageValidation:
    """Check one image. The returned record is kept even when the image is rejected."""
    size = len(payload)
    if size == 0:
        return _result(
            accepted=False, reason="empty_file", width=0, height=0,
            image_format="", size=0, rgb_convertible=False,
        )
    if max_bytes is not None and size > max_bytes:
        return _result(
            accepted=False, reason="file_too_large", width=0, height=0,
            image_format="", size=size, rgb_convertible=False,
        )
    try:
        with Image.open(BytesIO(payload)) as image:
            image.load()
            image_format = image.format or ""
            if image_format not in SUPPORTED_FORMATS:
                return _result(
                    accepted=False, reason="unsupported_format", width=image.size[0],
                    height=image.size[1], image_format=image_format, size=size,
                    rgb_convertible=False,
                )
            oriented = ImageOps.exif_transpose(image)
            rgb = oriented.convert("RGB")
            width, height = rgb.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return _result(
            accepted=False, reason="corrupt_image", width=0, height=0,
            image_format="", size=size, rgb_convertible=False,
        )
    if width <= 0 or height <= 0:
        return _result(
            accepted=False, reason="empty_dimensions", width=width, height=height,
            image_format=image_format, size=size, rgb_convertible=True,
        )
    if width * height > max_pixels:
        return _result(
            accepted=False, reason="too_many_pixels", width=width, height=height,
            image_format=image_format, size=size, rgb_convertible=True,
        )
    if width < min_width or height < min_height:
        return _result(
            accepted=False, reason="below_minimum_resolution", width=width, height=height,
            image_format=image_format, size=size, rgb_convertible=True,
        )
    return _result(
        accepted=True, reason="", width=width, height=height,
        image_format=image_format, size=size, rgb_convertible=True,
    )
