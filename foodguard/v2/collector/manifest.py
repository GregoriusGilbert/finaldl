"""Versioned V2 sample records. Invalid rows are rejected and are not dropped silently."""

import csv
import json
import uuid
from pathlib import Path

from foodguard.v2.collector.config import FRESHNESS_LABELS, METADATA_VERSION, OOD_GROUPS
from foodguard.v2.collector.models import SampleRecord


class ManifestError(ValueError):
    """One or more manifest fields violate the V2 schema."""


def load_canonical_labels(taxonomy_csv: Path) -> tuple[str, ...]:
    """Read the approved Phase 16B names. This function does not write the file."""
    with taxonomy_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    names = tuple(row["canonical_english_name"] for row in rows)
    if len(names) != 50 or len(set(names)) != 50:
        raise ManifestError("The approved taxonomy must contain 50 unique class names.")
    return names


def new_sample_id() -> str:
    return uuid.uuid4().hex


def validate_sample(record: SampleRecord, canonical_labels: tuple[str, ...]) -> None:
    """Raise ManifestError when a record breaks label, freshness, or OOD rules."""
    if record.metadata_version != METADATA_VERSION:
        raise ManifestError(f"Unsupported metadata_version '{record.metadata_version}'.")
    if not record.sample_id or not record.sha256 or not record.source_id:
        raise ManifestError("sample_id, sha256, and source_id are required.")
    if record.ood_group not in OOD_GROUPS and record.ood_group is not None:
        raise ManifestError(f"Unknown ood_group '{record.ood_group}'.")
    if record.freshness_label is not None and record.freshness_label not in FRESHNESS_LABELS:
        raise ManifestError(f"Invalid freshness label '{record.freshness_label}'.")
    if record.ood_group is not None:
        if record.canonical_label:
            raise ManifestError("An OOD sample must not receive a known produce label.")
        if record.freshness_label is not None:
            raise ManifestError("An OOD sample must not receive a freshness label.")
        return
    if record.canonical_label not in canonical_labels:
        raise ManifestError(f"Unknown canonical label '{record.canonical_label}'.")


def dumps_record(record: SampleRecord) -> str:
    validate_sample_fields_present(record)
    return json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"))


def validate_sample_fields_present(record: SampleRecord) -> None:
    payload = record.to_dict()
    required = (
        "sample_id", "sha256", "phash", "source_id", "dataset_name", "source_image_id",
        "source_url", "local_path", "license_id", "license_url", "attribution",
        "canonical_label", "freshness_label", "ood_group", "width", "height",
        "image_format", "file_size_bytes", "validation_status", "rejection_reason",
        "acquisition_timestamp", "metadata_version",
    )
    missing = [name for name in required if name not in payload]
    if missing:
        raise ManifestError("Missing manifest fields: " + ", ".join(missing))


class ManifestStore:
    """Append-only JSONL manifest inside a caller-supplied V2 directory."""

    def __init__(self, path: Path, canonical_labels: tuple[str, ...]) -> None:
        self.path = path
        self.canonical_labels = canonical_labels
        self.records: list[SampleRecord] = []

    def add(self, record: SampleRecord) -> None:
        validate_sample(record, self.canonical_labels)
        self.records.append(record)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(dumps_record(record) + "\n")

    def load(self) -> int:
        """Read an existing JSONL file. Does not rewrite it."""
        if self.records:
            raise ManifestError("Manifest records are already loaded.")
        if not self.path.exists():
            return 0
        with self.path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    payload = json.loads(line)
                    record = SampleRecord(**payload)
                except (json.JSONDecodeError, TypeError) as exc:
                    raise ManifestError(f"Invalid manifest line {line_number}.") from exc
                validate_sample(record, self.canonical_labels)
                self.records.append(record)
        return len(self.records)

    def accepted_sha256(self) -> set[str]:
        return {
            record.sha256
            for record in self.records
            if record.validation_status == "accepted" and record.eligible_for_target
        }
