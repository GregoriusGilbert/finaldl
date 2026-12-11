"""Dataset discovery, split ratios, and preprocessing."""

import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from foodguard.config import FRESHNESS_CLASSES, FRUIT_CLASSES
from foodguard.data import (
    SquarePad,
    build_transforms,
    create_split,
    discover_samples,
    split_counts,
    stratify_split,
)


class SplitCountTests(unittest.TestCase):
    def test_large_groups_match_the_70_15_15_target(self) -> None:
        self.assertEqual(split_counts(20), (14, 3, 3))
        self.assertEqual(split_counts(100), (70, 15, 15))

    def test_small_groups_still_fill_every_split(self) -> None:
        self.assertEqual(split_counts(3), (1, 1, 1))

    def test_groups_smaller_than_three_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            split_counts(2)


class DiscoverTests(unittest.TestCase):
    def test_nested_combined_and_alias_folders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._touch(root / "fresh_apple" / "a.JPG")
            self._touch(root / "rotten-bananas" / "b.png")
            self._touch(root / "stale_guava" / "c.jpeg")
            self._touch(root / "freshapples" / "d.jpg")
            self._touch(root / "orange" / "spoiled" / "e.jpg")
            self._touch(root / "orange" / "loose.jpg")
            self._touch(root / "readme.txt")
            (root / "unknown").mkdir()
            samples, notes = discover_samples(root)

        found = {(sample["fruit"], sample["freshness"]) for sample in samples}
        self.assertIn(("apple", "fresh"), found)
        self.assertIn(("banana", "rotten"), found)
        self.assertIn(("guava", "rotten"), found)
        self.assertIn(("orange", "rotten"), found)
        self.assertEqual(len(samples), 5)
        self.assertTrue(any("unknown" in note for note in notes))
        self.assertTrue(any("directly inside" in note for note in notes))

    def test_split_is_stratified_disjoint_and_repeatable(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for fruit in FRUIT_CLASSES:
                for freshness in FRESHNESS_CLASSES:
                    for index in range(20):
                        self._touch(root / fruit / freshness / f"{index:02d}.jpg")
            samples, _notes = discover_samples(root)
            first = stratify_split(samples, seed=42)
            second = stratify_split(samples, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(len(first["train"]), 224)
        self.assertEqual(len(first["val"]), 48)
        self.assertEqual(len(first["test"]), 48)
        train_paths = {sample["path"] for sample in first["train"]}
        val_paths = {sample["path"] for sample in first["val"]}
        test_paths = {sample["path"] for sample in first["test"]}
        self.assertEqual(len(train_paths | val_paths | test_paths), 320)
        self.assertEqual(train_paths & val_paths, set())
        self.assertEqual(train_paths & test_paths, set())
        self.assertEqual(val_paths & test_paths, set())

    def test_create_split_refuses_to_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for fruit in FRUIT_CLASSES:
                for freshness in FRESHNESS_CLASSES:
                    for index in range(3):
                        self._touch(root / fruit / freshness / f"{index}.png")
            destination = root / "split.json"
            create_split(root, destination, seed=7, check_images=False, force=False)
            with self.assertRaises(FileExistsError):
                create_split(root, destination, seed=7, check_images=False, force=False)

    def test_square_pad_and_eval_transform_are_deterministic(self) -> None:
        padded = SquarePad()(Image.new("RGB", (30, 10), (1, 2, 3)))
        self.assertEqual(padded.size, (30, 30))
        image = Image.new("RGB", (80, 40), (200, 10, 10))
        transform = build_transforms("test")
        first = transform(image)
        second = transform(image)
        self.assertEqual(tuple(first.shape), (3, 224, 224))
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(torch.isfinite(first).all())

    def _touch(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"placeholder")


if __name__ == "__main__":
    unittest.main()
