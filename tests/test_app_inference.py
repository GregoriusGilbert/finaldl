"""Streamlit inference path: checkpoint load, preprocessing, predictions."""

from __future__ import annotations

import unittest
from pathlib import Path
import torch
from PIL import Image

from foodguard.inference import (
    DEFAULT_CHECKPOINT,
    load_checkpoint,
    predict_image,
    resolve_class_names,
    _validate_logits,
)
from foodguard.preprocessing import build_preprocess_transforms, decode_to_rgb
from foodguard.produce_labels import load_label_mapping, produce_class_names, freshness_class_names

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EFFICIENTNET_CKPT = PROJECT_ROOT / DEFAULT_CHECKPOINT


@unittest.skipUnless(EFFICIENTNET_CKPT.is_file(), "Phase 13 EfficientNet checkpoint required")
class EfficientNetCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.device = torch.device("cpu")
        cls.model, cls.payload, cls.device = load_checkpoint(EFFICIENTNET_CKPT, device=cls.device)

    def test_checkpoint_loads_on_cpu(self) -> None:
        self.assertEqual(self.payload["model_name"], "efficientnet_b0")
        produce, fresh = resolve_class_names(self.payload)
        self.assertEqual(len(produce), 21)
        self.assertEqual(len(fresh), 2)

    def test_output_shapes_rgb(self) -> None:
        image = Image.new("RGB", (256, 256), color=(120, 80, 40))
        out = predict_image(self.model, image, self.payload, self.device)
        self.assertEqual(len(out["produce"]["probabilities"]), 21)
        self.assertEqual(len(out["freshness"]["probabilities"]), 2)
        self.assertIn("top_k", out["produce"])
        self.assertEqual(len(out["produce"]["top_k"]), 3)

    def test_grayscale_and_rgba_decode(self) -> None:
        gray = Image.new("L", (200, 200), color=128)
        rgba = Image.new("RGBA", (200, 200), color=(255, 0, 0, 128))
        for img in (gray, rgba):
            rgb = decode_to_rgb(img)
            self.assertEqual(rgb.mode, "RGB")
            out = predict_image(self.model, rgb, self.payload, self.device)
            self.assertIn(out["freshness"]["label"].lower(), {"fresh", "rotten"})

    def test_preprocessing_matches_eval_pipeline(self) -> None:
        transform = build_preprocess_transforms("test", image_size=224, augment=False)
        image = decode_to_rgb(Image.new("RGB", (300, 400), color=(10, 20, 30)))
        tensor = transform(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))

    def test_confidence_in_unit_interval(self) -> None:
        image = Image.new("RGB", (224, 224), color=(200, 200, 200))
        out = predict_image(self.model, image, self.payload, self.device)
        self.assertGreaterEqual(float(out["produce"]["confidence"]), 0.0)
        self.assertLessEqual(float(out["produce"]["confidence"]), 1.0)

    def test_invalid_logits_rejected(self) -> None:
        with self.assertRaises(ValueError):
            _validate_logits(
                torch.tensor([[float("nan")] * 21]),
                torch.zeros(1, 2),
                21,
                2,
            )


class MissingCheckpointTests(unittest.TestCase):
    def test_missing_checkpoint_raises(self) -> None:
        path = PROJECT_ROOT / "outputs" / "experiments" / "does_not_exist" / "best.pt"
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(path, device=torch.device("cpu"))


class ProduceMappingTests(unittest.TestCase):
    def test_label_mapping_order_matches_payload(self) -> None:
        if not EFFICIENTNET_CKPT.is_file():
            self.skipTest("checkpoint missing")
        _, payload, _ = load_checkpoint(EFFICIENTNET_CKPT, device=torch.device("cpu"))
        produce, fresh = resolve_class_names(payload)
        mapping = load_label_mapping()
        self.assertEqual(produce, list(produce_class_names(mapping)))
        self.assertEqual(fresh, list(freshness_class_names(mapping)))


class InvalidImageTests(unittest.TestCase):
    def test_inspect_rejects_empty(self) -> None:
        from foodguard.validate import inspect_image

        with self.assertRaises(ValueError):
            inspect_image("photo.png", b"", enforce_upload_limit=False)


if __name__ == "__main__":
    unittest.main()