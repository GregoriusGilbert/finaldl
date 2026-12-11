"""V2 collector infrastructure. Uses synthetic images only."""

import io
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from foodguard.v2.collector.adapters.external import ExternalSourceAdapter
from foodguard.v2.collector.adapters.synthetic import SyntheticSourceAdapter
from foodguard.v2.collector.config import MIN_HEIGHT, MIN_WIDTH
from foodguard.v2.collector.deduplication import DedupIndex, hamming_distance, perceptual_hash, sha256_hex
from foodguard.v2.collector.jobs import CollectorJob, JobConfig, WorkItem, backoff_seconds
from foodguard.v2.collector.manifest import ManifestError, ManifestStore, load_canonical_labels, validate_sample
from foodguard.v2.collector.models import SampleRecord, SourceImage, SourceRecord
from foodguard.v2.collector.registry import SourceRegistry, licenses_can_be_combined
from foodguard.v2.collector.reporting import build_class_report
from foodguard.v2.collector.storage import PathIsolationError, ensure_v2_tree, write_bytes
from foodguard.v2.collector.validation import validate_image_bytes

PROJECT = Path(__file__).resolve().parents[1]
TAXONOMY = PROJECT / "reports" / "v2" / "phase16b_approved_taxonomy.csv"


def _png(width: int, height: int, color: tuple[int, int, int]) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _stripes(vertical: bool) -> Image.Image:
    image = Image.new("RGB", (MIN_WIDTH, MIN_HEIGHT), (20, 40, 60))
    draw = ImageDraw.Draw(image)
    if vertical:
        for x in range(0, MIN_WIDTH, 16):
            draw.rectangle([x, 0, x + 8, MIN_HEIGHT - 1], fill=(10, 10, 10))
    else:
        for y in range(0, MIN_HEIGHT, 16):
            draw.rectangle([0, y, MIN_WIDTH - 1, y + 8], fill=(220, 220, 220))
    return image


def _gradient() -> Image.Image:
    image = Image.new("RGB", (MIN_WIDTH, MIN_HEIGHT))
    pixels = image.load()
    assert pixels is not None
    for y in range(MIN_HEIGHT):
        for x in range(MIN_WIDTH):
            pixels[x, y] = (x * 200 // (MIN_WIDTH - 1), y * 180 // (MIN_HEIGHT - 1), 40)
    return image


def _png_image(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _source(**overrides: object) -> SourceRecord:
    payload: dict[str, object] = {
        "source_id": "synthetic-cc-by",
        "dataset_name": "Synthetic produce",
        "provider": "FoodGuard tests",
        "source_url": "https://example.test/synthetic",
        "license_id": "CC-BY-4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": "FoodGuard synthetic test",
        "commercial_use_allowed": True,
        "derivatives_allowed": True,
        "redistribution_allowed": True,
        "local_caching_allowed": True,
        "verification_status": "verified",
        "verification_date": "2026-12-11",
        "notes": "Synthetic source. No download.",
        "acquisition_method": "in-memory",
        "class_names": ("Apple",),
    }
    payload.update(overrides)
    return SourceRecord(**payload)  # type: ignore[arg-type]


class RegistryTests(unittest.TestCase):
    def test_unknown_license_blocks_acquisition_even_when_marked_verified(self) -> None:
        registry = SourceRegistry()
        decision = registry.add(_source(license_id="unknown", license_url=""))
        self.assertFalse(decision.eligible)
        self.assertIn("license_unknown", decision.reasons)
        self.assertIn("license_url_missing", decision.reasons)

    def test_incomplete_evidence_requires_manual_review_and_is_blocked(self) -> None:
        registry = SourceRegistry()
        decision = registry.add(_source(verification_status="manual_review", attribution=""))
        self.assertFalse(decision.eligible)
        self.assertIn("not_verified", decision.reasons)
        self.assertIn("attribution_missing", decision.reasons)

    def test_verified_source_with_complete_evidence_is_eligible(self) -> None:
        registry = SourceRegistry()
        decision = registry.add(_source())
        self.assertTrue(decision.eligible)
        self.assertEqual(decision.reasons, ())

    def test_cc_by_and_cc_by_sa_are_not_combined(self) -> None:
        by_record = _source()
        sa_record = _source(
            source_id="synthetic-cc-by-sa",
            license_id="CC-BY-SA-4.0",
            license_url="https://creativecommons.org/licenses/by-sa/4.0/",
        )
        allowed, reason = licenses_can_be_combined([by_record, sa_record])
        self.assertFalse(allowed)
        self.assertEqual(reason, "mixed_licenses")
        same, same_reason = licenses_can_be_combined([by_record, by_record])
        self.assertTrue(same)
        self.assertEqual(same_reason, "single_verified_license")


class ImageValidationTests(unittest.TestCase):
    def test_large_enough_png_is_accepted_without_resizing(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (10, 20, 30))
        result = validate_image_bytes(payload)
        self.assertTrue(result.accepted)
        self.assertEqual((result.width, result.height), (MIN_WIDTH, MIN_HEIGHT))
        self.assertEqual(result.image_format, "PNG")
        self.assertEqual(result.rejection_reason, "")
        self.assertGreater(result.file_size_bytes, 0)
        self.assertTrue(result.validated_at.endswith("Z"))

    def test_below_minimum_resolution_is_rejected_and_not_upscaled(self) -> None:
        payload = _png(100, 100, (1, 2, 3))
        result = validate_image_bytes(payload)
        self.assertFalse(result.accepted)
        self.assertEqual(result.rejection_reason, "below_minimum_resolution")
        self.assertEqual((result.width, result.height), (100, 100))

    def test_corrupt_and_empty_files_are_rejected(self) -> None:
        empty = validate_image_bytes(b"")
        corrupt = validate_image_bytes(b"this is not an image")
        self.assertEqual(empty.rejection_reason, "empty_file")
        self.assertEqual(corrupt.rejection_reason, "corrupt_image")
        self.assertFalse(empty.accepted)
        self.assertFalse(corrupt.accepted)

    def test_optional_file_size_limit_rejects_without_dropping_the_result(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (4, 5, 6))
        result = validate_image_bytes(payload, max_bytes=10)
        self.assertFalse(result.accepted)
        self.assertEqual(result.rejection_reason, "file_too_large")
        self.assertEqual(result.file_size_bytes, len(payload))


class DedupTests(unittest.TestCase):
    def test_exact_duplicate_links_a_second_source_without_a_second_acceptance(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (7, 8, 9))
        digest = sha256_hex(payload)
        index = DedupIndex()
        index.remember(digest, "a" * 16, "sample-1")
        self.assertEqual(index.exact_sample_id(digest), "sample-1")
        self.assertEqual(index.exact_sample_id(sha256_hex(b"other")), None)

    def test_identical_images_have_distance_zero_and_different_images_are_farther(self) -> None:
        first = _stripes(vertical=False)
        same = _stripes(vertical=False)
        other = _stripes(vertical=True)
        left = perceptual_hash(first)
        right = perceptual_hash(same)
        far = perceptual_hash(other)
        self.assertEqual(hamming_distance(left, right), 0)
        self.assertGreater(hamming_distance(left, far), 10)
        index = DedupIndex(threshold=10)
        index.remember(sha256_hex(b"a"), left, "sample-1")
        match = index.nearest(far)
        self.assertIsNone(match)
        near = index.nearest(right)
        assert near is not None
        self.assertEqual(near.sample_id, "sample-1")
        self.assertEqual(near.distance, 0)


class ManifestTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = load_canonical_labels(TAXONOMY)
        self.assertEqual(len(self.labels), 50)

    def _record(self, **overrides: object) -> SampleRecord:
        payload: dict[str, object] = {
            "sample_id": "s1",
            "sha256": "ab" * 32,
            "phash": "cd" * 8,
            "source_id": "synthetic-cc-by",
            "dataset_name": "Synthetic produce",
            "source_image_id": "img-1",
            "source_url": "https://example.test/synthetic",
            "local_path": "validated/ab.png",
            "license_id": "CC-BY-4.0",
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "attribution": "FoodGuard synthetic test",
            "canonical_label": "Apple",
            "freshness_label": None,
            "ood_group": None,
            "width": 224,
            "height": 224,
            "image_format": "PNG",
            "file_size_bytes": 10,
            "validation_status": "accepted",
            "rejection_reason": "",
            "acquisition_timestamp": "2026-12-11T00:00:00Z",
            "source_label": "apple_photo",
            "eligible_for_target": True,
        }
        payload.update(overrides)
        return SampleRecord(**payload)  # type: ignore[arg-type]

    def test_invalid_canonical_and_freshness_labels_are_rejected(self) -> None:
        with self.assertRaisesRegex(ManifestError, "Unknown canonical label"):
            validate_sample(self._record(canonical_label="Not A Fruit"), self.labels)
        with self.assertRaisesRegex(ManifestError, "Invalid freshness"):
            validate_sample(self._record(freshness_label="stale"), self.labels)

    def test_ood_samples_cannot_carry_a_known_label_or_freshness(self) -> None:
        with self.assertRaisesRegex(ManifestError, "known produce"):
            validate_sample(
                self._record(ood_group="unseen_produce", canonical_label="Apple", freshness_label=None),
                self.labels,
            )
        with self.assertRaisesRegex(ManifestError, "freshness"):
            validate_sample(
                self._record(ood_group="non_produce", canonical_label=None, freshness_label="fresh"),
                self.labels,
            )
        validate_sample(
            self._record(ood_group="quality_reject", canonical_label=None, freshness_label=None, eligible_for_target=False),
            self.labels,
        )

    def test_null_freshness_is_valid_for_a_known_class(self) -> None:
        validate_sample(self._record(freshness_label=None), self.labels)
        validate_sample(self._record(freshness_label="fresh"), self.labels)
        validate_sample(self._record(freshness_label="rotten"), self.labels)

    def test_load_reads_existing_jsonl_without_rewriting_it(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "samples.jsonl"
            store = ManifestStore(path, self.labels)
            store.add(self._record())
            text = path.read_text(encoding="utf-8")
            restored = ManifestStore(path, self.labels)
            self.assertEqual(restored.load(), 1)
            self.assertEqual(restored.records[0].canonical_label, "Apple")
            self.assertEqual(path.read_text(encoding="utf-8"), text)


class JobAndReportTests(unittest.TestCase):
    def setUp(self) -> None:
        self.labels = load_canonical_labels(TAXONOMY)
        self.temporary = tempfile.TemporaryDirectory()
        self.project = Path(self.temporary.name) / "project"
        self.v1_image = self.project / "data" / "raw" / "freshness44" / "keep.jpg"
        self.v1_image.parent.mkdir(parents=True)
        self.v1_image.write_bytes(b"v1-bytes")
        self.v2_root = self.project / "data" / "v2"
        ensure_v2_tree(self.project, self.v2_root)
        self.manifest = ManifestStore(self.v2_root / "manifests" / "samples.jsonl", self.labels)
        self.registry = SourceRegistry()
        self.registry.add(_source())
        self.registry.add(_source(source_id="second-source", dataset_name="Second synthetic"))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _job(self, **config: object) -> CollectorJob:
        base = {
            "source_ids": ["synthetic-cc-by"],
            "target_classes": ["Apple"],
        }
        base.update(config)
        return CollectorJob.create(
            self.project,
            self.v2_root,
            self.manifest,
            self.registry,
            JobConfig(**base),  # type: ignore[arg-type]
        )

    def _item(self, image_id: str, payload: bytes, source_id: str = "synthetic-cc-by") -> WorkItem:
        image = SourceImage(
            source_id=source_id,
            source_image_id=image_id,
            source_url="https://example.test/synthetic",
            class_name_at_source="studio apple",
            license_id="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            attribution="FoodGuard synthetic test",
        )
        return WorkItem(
            image=image,
            canonical_label="Apple",
            freshness_label=None,
            ood_group=None,
            fetch=lambda: payload,
        )

    def test_job_checkpoint_resume_skips_accepted_hashes(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (12, 80, 20))
        job = self._job()
        self.assertEqual(job.state.status, "pending")
        job.process(self._item("img-1", payload))
        self.assertEqual(job.state.accepted_count, 1)
        self.assertEqual(job.state.status, "pending")
        restored = CollectorJob.load(
            self.project, self.v2_root, job.state.job_id, self.manifest, self.registry,
        )
        restored.process(self._item("img-1", payload))
        self.assertEqual(restored.state.accepted_count, 1)
        self.assertEqual(len(restored.manifest.accepted_sha256()), 1)

    def test_retry_limit_records_backoff_and_stops(self) -> None:
        calls = {"count": 0}

        def fail() -> bytes:
            calls["count"] += 1
            raise TimeoutError("synthetic timeout")

        delays: list[float] = []
        job = self._job(max_retries=2, fail_on_exhausted_retry=True)
        job.sleeper = delays.append
        image = SourceImage(
            source_id="synthetic-cc-by",
            source_image_id="img-fail",
            source_url="https://example.test/synthetic",
            class_name_at_source="studio apple",
            license_id="CC-BY-4.0",
            license_url="https://creativecommons.org/licenses/by/4.0/",
            attribution="FoodGuard synthetic test",
        )
        item = WorkItem(image=image, canonical_label="Apple", freshness_label=None, ood_group=None, fetch=fail)
        with self.assertRaises(RuntimeError):
            job.process(item)
        self.assertEqual(calls["count"], 3)
        self.assertEqual(delays, [backoff_seconds(1), backoff_seconds(2)])
        self.assertEqual(job.state.status, "failed")
        self.assertEqual(job.state.accepted_count, 0)

    def test_exact_duplicate_from_a_second_source_is_linked_once(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (30, 60, 90))
        job = self._job(source_ids=["synthetic-cc-by", "second-source"])
        job.process(self._item("img-a", payload, "synthetic-cc-by"))
        second = job.process(self._item("img-b", payload, "second-source"))
        assert second is not None
        self.assertEqual(second.validation_status, "duplicate_reference")
        self.assertEqual(second.source_id, "second-source")
        self.assertEqual(job.state.accepted_count, 1)
        self.assertEqual(job.state.duplicate_count, 1)

    def test_near_duplicate_is_flagged_and_not_counted_toward_the_target(self) -> None:
        base_image = _gradient()
        job = self._job()
        job.process(self._item("img-base", _png_image(base_image)))
        near_image = base_image.copy()
        near_image.putpixel((0, 0), (255, 255, 255))
        near_image.putpixel((1, 0), (255, 255, 255))
        near_image.putpixel((0, 1), (255, 255, 255))
        near_image.putpixel((1, 1), (255, 255, 255))
        flagged = job.process(self._item("img-near", _png_image(near_image)))
        assert flagged is not None
        self.assertEqual(flagged.validation_status, "flagged_near_duplicate")
        self.assertIsNotNone(flagged.phash_distance)
        self.assertGreater(flagged.phash_distance or 0, 0)
        self.assertLessEqual(flagged.phash_distance or 0, 10)
        self.assertTrue((self.v2_root / flagged.local_path).is_file())
        report = build_class_report(self.labels, self.manifest, self.registry)
        apple = next(row for row in report if row.canonical_label == "Apple")
        self.assertEqual(apple.eligible_count, 1)
        self.assertEqual(apple.near_duplicate_flagged_count, 1)
        self.assertEqual(apple.remaining_target, 999)
        self.assertLess(apple.completion_percent, 1)

    def test_class_report_starts_at_zero_and_ignores_v1_files(self) -> None:
        self.assertTrue(self.v1_image.is_file())
        report = build_class_report(self.labels, self.manifest, self.registry)
        self.assertEqual(len(report), 50)
        self.assertTrue(all(row.eligible_count == 0 for row in report))
        self.assertTrue(all(row.target_count == 1000 for row in report))
        self.assertTrue(all(row.license_eligibility == "no_acquired_source" for row in report))
        self.assertTrue(all(row.freshness_unknown_count == 0 for row in report))

    def test_external_adapter_refuses_to_fetch(self) -> None:
        adapter = ExternalSourceAdapter(_source(source_id="fruits-360"))
        self.assertEqual(adapter.list_images(), ())
        with self.assertRaisesRegex(Exception, "not authorized"):
            adapter.fetch("any-id")

    def test_v2_writes_stay_inside_the_v2_root(self) -> None:
        written = write_bytes(self.project, self.v2_root, "validated/sample.png", _png(8, 8, (1, 1, 1)))
        self.assertTrue(str(written).endswith("data/v2/validated/sample.png"))
        with self.assertRaises(PathIsolationError):
            write_bytes(self.project, self.v2_root, "../raw/freshness44/keep.jpg", b"nope")
        with self.assertRaises(PathIsolationError):
            write_bytes(self.project, self.project / "data" / "raw", "freshness44/new.jpg", b"nope")
        self.assertEqual(self.v1_image.read_bytes(), b"v1-bytes")

    def test_blocked_source_does_not_accept_an_image(self) -> None:
        registry = SourceRegistry()
        registry.add(_source(verification_status="manual_review"))
        manifest = ManifestStore(self.v2_root / "manifests" / "blocked.jsonl", self.labels)
        job = CollectorJob.create(
            self.project,
            self.v2_root,
            manifest,
            registry,
            JobConfig(source_ids=["synthetic-cc-by"], target_classes=["Apple"]),
        )
        result = job.process(self._item("img-blocked", _png(MIN_WIDTH, MIN_HEIGHT, (1, 2, 3))))
        self.assertIsNone(result)
        self.assertEqual(job.state.accepted_count, 0)
        self.assertEqual(job.state.rejected_count, 1)
        self.assertEqual(manifest.records, [])


class SyntheticAdapterTests(unittest.TestCase):
    def test_adapter_lists_metadata_without_changing_bytes(self) -> None:
        payload = _png(MIN_WIDTH, MIN_HEIGHT, (9, 9, 9))
        adapter = SyntheticSourceAdapter(_source(), {"img-1": (payload, "Apple")})
        described = adapter.describe()
        self.assertEqual(described.source_id, "synthetic-cc-by")
        listed = adapter.list_images()
        self.assertEqual(listed[0].source_image_id, "img-1")
        self.assertEqual(adapter.fetch("img-1"), payload)


if __name__ == "__main__":
    unittest.main()
