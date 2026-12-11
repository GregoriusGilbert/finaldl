"""Tests for Freshness44 split manifests and assignment logic."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from foodguard import freshness44_splits as fs


class Freshness44SplitLogicTests(unittest.TestCase):
    def test_greedy_assignment_is_deterministic(self) -> None:
        records = [
            fs.ImageRecord(
                image_path=f"data/raw/freshness44/Freshness44/A_Fresh/{i}.jpg",
                sha256=f"hash{i:04d}",
                group_id=f"hash{i:04d}",
                original_folder="A_Fresh",
                produce_label="Apple",
                produce_index=0,
                freshness_label="Fresh",
                freshness_index=0,
            )
            for i in range(30)
        ]
        groups = fs.build_groups(records)
        a = fs.assign_groups(groups, len(records))
        b = fs.assign_groups(groups, len(records))
        self.assertEqual(a, b)
        path_splits = [a[r.image_path] for r in records]
        self.assertEqual(len(path_splits), len(records))
        self.assertEqual(set(path_splits), {"train", "validation", "test"})


class Freshness44ManifestIntegrationTests(unittest.TestCase):
    def test_on_disk_manifests_if_present(self) -> None:
        root = fs.DEFAULT_OUTPUT_DIR
        required = ["train.csv", "validation.csv", "test.csv", "split_manifest.json", "split_summary.json"]
        if not root.is_dir():
            self.skipTest("Split manifests not generated on this machine")
        for name in required:
            self.assertTrue((root / name).is_file(), f"missing {name}")

        records: list[fs.ImageRecord] = []
        for split in fs.SPLIT_NAMES:
            with (root / f"{split}.csv").open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    records.append(
                        fs.ImageRecord(
                            image_path=row["image_path"],
                            sha256=row["sha256"],
                            group_id=row["group_id"],
                            original_folder=row["original_folder"],
                            produce_label=row["produce_label"],
                            produce_index=int(row["produce_index"]),
                            freshness_label=row["freshness_label"],
                            freshness_index=int(row["freshness_index"]),
                            split=row["split"],  # type: ignore[arg-type]
                            sample_status=row["sample_status"],
                        )
                    )

        excluded = fs.load_excluded_paths()
        mapping = fs.load_label_mapping()
        validation = fs.validate_manifests(records, excluded, mapping, run_phash_validation=False)
        self.assertEqual(validation["status"], "PASS")
        self.assertEqual(validation["total_rows"], 53612)
        summary = json.loads((root / "split_summary.json").read_text(encoding="utf-8"))
        total = summary["total_rows"]
        for split in fs.SPLIT_NAMES:
            self.assertGreater(summary["split_counts"][split], 0)
        self.assertEqual(sum(summary["split_counts"].values()), total)


if __name__ == "__main__":
    unittest.main()