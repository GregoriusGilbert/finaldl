"""Manifest dataset tests with tiny synthetic fixtures."""

import csv
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from foodguard.manifest_dataset import Freshness44ManifestDataset, load_manifest_csv
from foodguard.preprocessing import build_preprocess_transforms
from foodguard.produce_labels import load_label_mapping


class ManifestDatasetTests(unittest.TestCase):
    def test_tiny_manifest_loads_and_returns_batch_fields(self) -> None:
        mapping = load_label_mapping()
        produce = mapping["produce_classes"][0]
        fresh = mapping["freshness_classes"][0]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rel = Path("data/raw/freshness44/Freshness44/Apple_Fresh/tiny.jpg")
            image_path = root / rel
            image_path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (32, 32), (5, 6, 7)).save(image_path)

            manifest = root / "train.csv"
            fieldnames = [
                "image_path",
                "sha256",
                "group_id",
                "original_folder",
                "produce_label",
                "produce_index",
                "freshness_label",
                "freshness_index",
                "split",
                "sample_status",
            ]
            with manifest.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerow(
                    {
                        "image_path": rel.as_posix(),
                        "sha256": "abc",
                        "group_id": "abc",
                        "original_folder": "Apple_Fresh",
                        "produce_label": produce,
                        "produce_index": 0,
                        "freshness_label": fresh,
                        "freshness_index": 0,
                        "split": "train",
                        "sample_status": "eligible",
                    }
                )
            rows = load_manifest_csv(manifest, expected_split="train")
            dataset = Freshness44ManifestDataset(
                rows,
                build_preprocess_transforms("validation", augment=False),
                root,
            )
            sample = dataset[0]
            self.assertEqual(sample["image_path"], rel.as_posix())
            self.assertEqual(tuple(sample["image"].shape), (3, 224, 224))


if __name__ == "__main__":
    unittest.main()