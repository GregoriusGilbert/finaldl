"""Local file adapter reads registered files and refuses paths outside its root."""

import tempfile
import unittest
from pathlib import Path

from foodguard.v2.collector.adapters.local_files import LocalFileAdapter
from foodguard.v2.collector.models import SourceRecord


def _record() -> SourceRecord:
    return SourceRecord(
        source_id="local-test",
        dataset_name="Local test",
        provider="FoodGuard tests",
        source_url="https://example.test/local",
        license_id="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/legalcode",
        attribution="FoodGuard synthetic test",
        commercial_use_allowed=True,
        derivatives_allowed=True,
        redistribution_allowed=True,
        local_caching_allowed=True,
        verification_status="verified",
        verification_date="2026-12-11",
        notes="Synthetic file. No download.",
    )


class LocalFileAdapterTests(unittest.TestCase):
    def test_fetch_reads_bytes_and_refuses_paths_outside_the_root(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "inside.jpg"
            source.write_bytes(b"image-bytes")
            outside = root.parent / "outside.jpg"
            adapter = LocalFileAdapter(_record(), root, {"inside": (source, "Apple")})
            self.assertEqual(adapter.fetch("inside"), b"image-bytes")
            self.assertEqual(source.read_bytes(), b"image-bytes")
            with self.assertRaises(ValueError):
                LocalFileAdapter(_record(), root, {"outside": (outside, "Apple")})


if __name__ == "__main__":
    unittest.main()
