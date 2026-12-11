"""Upload validation for supported and unreadable files."""

import io
import unittest

from PIL import Image

from foodguard import validate
from foodguard.validate import inspect_image


class ValidateTests(unittest.TestCase):
    def test_png_and_jpeg_are_accepted(self) -> None:
        png = self._encoded("PNG")
        jpeg = self._encoded("JPEG")
        self.assertEqual(inspect_image("fruit.png", png, enforce_upload_limit=True).size, (32, 40))
        self.assertEqual(inspect_image("fruit.jpg", jpeg, enforce_upload_limit=True).mode, "RGB")
        self.assertEqual(inspect_image("fruit.jpeg", jpeg, enforce_upload_limit=True).mode, "RGB")

    def test_unsupported_empty_and_undecodable_files_are_rejected(self) -> None:
        png = self._encoded("PNG")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            inspect_image("notes.txt", png, enforce_upload_limit=True)
        with self.assertRaisesRegex(ValueError, "empty"):
            inspect_image("fruit.jpg", b"", enforce_upload_limit=True)
        with self.assertRaisesRegex(ValueError, "could not be read"):
            inspect_image("fruit.jpg", b"this is not a photo", enforce_upload_limit=True)

    def test_tiny_and_oversized_uploads_are_rejected(self) -> None:
        tiny = io.BytesIO()
        Image.new("RGB", (8, 8), (1, 2, 3)).save(tiny, format="PNG")
        with self.assertRaisesRegex(ValueError, "too small"):
            inspect_image("fruit.png", tiny.getvalue(), enforce_upload_limit=True)

        original_limit = validate.MAX_UPLOAD_BYTES
        validate.MAX_UPLOAD_BYTES = 10
        try:
            with self.assertRaisesRegex(ValueError, "10 MB"):
                inspect_image("fruit.png", self._encoded("PNG"), enforce_upload_limit=True)
        finally:
            validate.MAX_UPLOAD_BYTES = original_limit

    def _encoded(self, image_format: str) -> bytes:
        buffer = io.BytesIO()
        Image.new("RGB", (32, 40), (12, 80, 20)).save(buffer, format=image_format)
        return buffer.getvalue()


if __name__ == "__main__":
    unittest.main()
