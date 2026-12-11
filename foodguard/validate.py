"""Image checks shared by dataset preparation and the web upload form."""

import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from foodguard.config import MAX_PIXELS, MAX_UPLOAD_BYTES, MIN_SIDE, SUPPORTED_EXTENSIONS


def inspect_image(filename: str, data: bytes, *, enforce_upload_limit: bool = False) -> Image.Image:
    """Return an oriented RGB image, or raise ValueError when the file cannot be used."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Unsupported file type. Upload a JPG, JPEG, or PNG image.")
    if len(data) == 0:
        raise ValueError("The file is empty.")
    if enforce_upload_limit and len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("The file is larger than 10 MB.")

    encoded = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None or decoded.size == 0:
        raise ValueError("The file could not be read as an image.")

    try:
        with Image.open(io.BytesIO(data)) as image:
            oriented = ImageOps.exif_transpose(image)
            rgb = oriented.convert("RGB")
            width, height = rgb.size
            if width < MIN_SIDE or height < MIN_SIDE:
                raise ValueError(
                    f"The image is too small. Use a photo at least {MIN_SIDE}×{MIN_SIDE} pixels."
                )
            if width * height > MAX_PIXELS:
                raise ValueError("The image resolution is too large to process.")
            return rgb.copy()
    except ValueError:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("The image could not be processed.") from exc


def image_file_is_readable(path: Path) -> tuple[bool, str]:
    try:
        data = path.read_bytes()
    except OSError as exc:
        return False, str(exc)
    try:
        inspect_image(path.name, data, enforce_upload_limit=False)
    except ValueError as exc:
        return False, str(exc)
    return True, ""
