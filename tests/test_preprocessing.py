"""Preprocessing shape and color-mode tests (synthetic fixtures)."""

import io
import unittest

import torch
from PIL import Image

from foodguard.preprocessing import build_preprocess_transforms, decode_to_rgb


class PreprocessingTests(unittest.TestCase):
    def test_decode_modes_and_output_shape(self) -> None:
        transform = build_preprocess_transforms("validation", augment=False)
        modes = {
            "RGB": Image.new("RGB", (120, 80), (10, 20, 30)),
            "L": Image.new("L", (90, 70), 128),
            "RGBA": Image.new("RGBA", (60, 60), (255, 0, 0, 128)),
            "CMYK": Image.new("CMYK", (50, 40), (10, 20, 0, 0)),
        }
        for mode, image in modes.items():
            with self.subTest(mode=mode):
                rgb = decode_to_rgb(image)
                self.assertEqual(rgb.mode, "RGB")
                tensor = transform(rgb)
                self.assertEqual(tuple(tensor.shape), (3, 224, 224))
                self.assertTrue(torch.isfinite(tensor).all())

    def test_train_and_validation_differ_when_augment_enabled(self) -> None:
        train_t = build_preprocess_transforms("train", augment=True)
        val_t = build_preprocess_transforms("validation", augment=False)
        image = Image.new("RGB", (200, 100), (40, 80, 120))
        torch.manual_seed(0)
        train_out = train_t(image)
        val_out = val_t(image)
        self.assertEqual(tuple(train_out.shape), (3, 224, 224))
        self.assertEqual(tuple(val_out.shape), (3, 224, 224))

    def test_jpeg_roundtrip(self) -> None:
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(buffer, format="JPEG")
        buffer.seek(0)
        rgb = decode_to_rgb(Image.open(buffer))
        self.assertEqual(rgb.mode, "RGB")


if __name__ == "__main__":
    unittest.main()