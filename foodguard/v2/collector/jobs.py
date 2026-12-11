"""Resumable collector jobs. This module does not schedule work and does not download."""

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Callable
from uuid import uuid4

from PIL import Image

from foodguard.v2.collector.adapters.base import AcquisitionNotAuthorized
from foodguard.v2.collector.config import (
    DEFAULT_BACKOFF_SECONDS,
    DEFAULT_MAX_RETRIES,
    DEFAULT_PHASH_THRESHOLD,
    JOB_STATUSES,
    TARGET_PER_CLASS,
)
from foodguard.v2.collector.deduplication import DedupIndex, perceptual_hash, sha256_hex
from foodguard.v2.collector.manifest import ManifestStore, new_sample_id
from foodguard.v2.collector.models import JobState, SampleRecord, SourceImage
from foodguard.v2.collector.registry import SourceRegistry, assess_source
from foodguard.v2.collector.storage import PathIsolationError, resolve_v2_path, write_bytes
from foodguard.v2.collector.validation import validate_image_bytes


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def backoff_seconds(attempt: int, base: float = DEFAULT_BACKOFF_SECONDS) -> float:
    """attempt is 1 for the first retry. The first try itself has no delay."""
    if attempt < 1:
        raise ValueError("Retry attempt must be at least 1.")
    return base * (2 ** (attempt - 1))


@dataclass
class WorkItem:
    image: SourceImage
    canonical_label: str | None
    freshness_label: str | None
    ood_group: str | None
    fetch: Callable[[], bytes]


@dataclass
class JobConfig:
    source_ids: list[str]
    target_classes: list[str]
    per_class_target: int = TARGET_PER_CLASS
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_seconds: float = DEFAULT_BACKOFF_SECONDS
    phash_threshold: int = DEFAULT_PHASH_THRESHOLD
    fail_on_exhausted_retry: bool = False
    max_bytes: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "source_ids": list(self.source_ids),
            "target_classes": list(self.target_classes),
            "per_class_target": self.per_class_target,
            "max_retries": self.max_retries,
            "backoff_base_seconds": self.backoff_base_seconds,
            "phash_threshold": self.phash_threshold,
            "fail_on_exhausted_retry": self.fail_on_exhausted_retry,
            "max_bytes": self.max_bytes,
        }


@dataclass
class CollectorJob:
    """One acquisition job. Checkpoints are JSON files under the V2 jobs directory."""

    project_root: Path
    v2_root: Path
    manifest: ManifestStore
    registry: SourceRegistry
    state: JobState
    dedup: DedupIndex = field(default_factory=DedupIndex)
    pause_requested: bool = False
    sleeper: Callable[[float], None] = field(default=lambda _seconds: None)

    @classmethod
    def create(
        cls,
        project_root: Path,
        v2_root: Path,
        manifest: ManifestStore,
        registry: SourceRegistry,
        config: JobConfig,
    ) -> "CollectorJob":
        now = utc_now()
        state = JobState(
            job_id=uuid4().hex,
            status="pending",
            config=config.to_dict(),
            source_ids=list(config.source_ids),
            target_classes=list(config.target_classes),
            per_class_target=config.per_class_target,
            created_at=now,
            updated_at=now,
        )
        job = cls(
            project_root=project_root,
            v2_root=v2_root,
            manifest=manifest,
            registry=registry,
            state=state,
            dedup=DedupIndex(threshold=config.phash_threshold),
        )
        job.checkpoint()
        return job

    def checkpoint_path(self) -> Path:
        return resolve_v2_path(
            self.project_root, self.v2_root, f"jobs/{self.state.job_id}.json",
        )

    def checkpoint(self) -> None:
        if self.state.status not in JOB_STATUSES:
            raise ValueError(f"Unknown job status '{self.state.status}'.")
        self.state.updated_at = utc_now()
        target = self.checkpoint_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(self.state.to_dict(), sort_keys=True, indent=2), encoding="utf-8")
        temporary.replace(target)

    @classmethod
    def load(
        cls,
        project_root: Path,
        v2_root: Path,
        job_id: str,
        manifest: ManifestStore,
        registry: SourceRegistry,
    ) -> "CollectorJob":
        path = resolve_v2_path(project_root, v2_root, f"jobs/{job_id}.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        state = JobState(**payload)
        threshold = int(state.config.get("phash_threshold", DEFAULT_PHASH_THRESHOLD))
        job = cls(
            project_root=project_root,
            v2_root=v2_root,
            manifest=manifest,
            registry=registry,
            state=state,
            dedup=DedupIndex(threshold=threshold),
        )
        for record in manifest.records:
            if record.validation_status == "accepted" and record.eligible_for_target and record.phash:
                job.dedup.remember(record.sha256, record.phash, record.sample_id)
        return job

    def request_pause(self) -> None:
        self.pause_requested = True

    def _record_failure(self, identifier: str, reason: str, attempts: int) -> None:
        self.state.error_count += 1
        self.state.failures.append(
            {"source_identifier": identifier, "reason": reason, "attempts": attempts, "at": utc_now()}
        )

    def _fetch_with_retries(self, item: WorkItem, identifier: str) -> bytes:
        max_retries = int(self.state.config["max_retries"])
        base = float(self.state.config["backoff_base_seconds"])
        attempt = 0
        while True:
            try:
                return item.fetch()
            except AcquisitionNotAuthorized:
                raise
            except Exception as exc:
                if attempt >= max_retries:
                    self._record_failure(identifier, f"{type(exc).__name__}: {exc}", attempt + 1)
                    if self.state.config.get("fail_on_exhausted_retry"):
                        self.state.status = "failed"
                        self.checkpoint()
                    raise
                attempt += 1
                delay = backoff_seconds(attempt, base)
                self.sleeper(delay)
                self.state.failures.append(
                    {
                        "source_identifier": identifier,
                        "reason": f"retry {attempt}: {type(exc).__name__}: {exc}",
                        "backoff_seconds": delay,
                        "at": utc_now(),
                    }
                )

    def process(self, item: WorkItem) -> SampleRecord | None:
        identifier = f"{item.image.source_id}:{item.image.source_image_id}"
        if identifier in self.state.processed_ids:
            return None
        source = self.registry.get(item.image.source_id)
        decision = assess_source(source)
        if not decision.eligible:
            self.state.rejected_count += 1
            self.state.processed_ids.append(identifier)
            self.state.last_processed_source_identifier = identifier
            self._record_failure(identifier, "source_not_eligible:" + ",".join(decision.reasons), 1)
            self.checkpoint()
            return None
        if item.image.license_id.strip().lower() in {"", "unknown", "not documented"}:
            self.state.rejected_count += 1
            self.state.processed_ids.append(identifier)
            self.state.last_processed_source_identifier = identifier
            self._record_failure(identifier, "image_license_unknown", 1)
            self.checkpoint()
            return None
        try:
            payload = self._fetch_with_retries(item, identifier)
        except AcquisitionNotAuthorized as exc:
            self._record_failure(identifier, str(exc), 1)
            self.state.status = "failed"
            self.checkpoint()
            raise
        except Exception:
            self.state.processed_ids.append(identifier)
            self.state.last_processed_source_identifier = identifier
            self.checkpoint()
            if self.state.status == "failed":
                raise RuntimeError(f"Retries exhausted for {identifier}.")
            return None
        digest = sha256_hex(payload)
        if digest in self.state.accepted_sha256 or self.dedup.exact_sample_id(digest) is not None:
            self.state.duplicate_count += 1
            record = self._build_record(
                item, payload, digest, "", validation_status="duplicate_reference",
                rejection_reason="exact_duplicate", eligible=False, duplicate_of=digest,
            )
            self.manifest.add(record)
            self.state.processed_ids.append(identifier)
            self.state.last_processed_source_identifier = identifier
            self.checkpoint()
            return record
        checked = validate_image_bytes(payload, max_bytes=self.state.config.get("max_bytes"))
        if not checked.accepted:
            self.state.rejected_count += 1
            record = self._build_record(
                item, payload, digest, "", validation_status="rejected",
                rejection_reason=checked.rejection_reason, eligible=False,
                width=checked.width, height=checked.height, image_format=checked.image_format,
            )
            self.manifest.add(record)
            self.state.processed_ids.append(identifier)
            self.state.last_processed_source_identifier = identifier
            self.checkpoint()
            return record
        with Image.open(BytesIO(payload)) as image:
            image.load()
            phash = perceptual_hash(image)
        match = self.dedup.nearest(phash)
        status = "accepted"
        eligible = True
        near_of = ""
        distance = None
        if match is not None and match.distance > 0:
            status = "flagged_near_duplicate"
            eligible = False
            near_of = match.sample_id
            distance = match.distance
            self.state.near_duplicate_count += 1
        elif match is not None and match.distance == 0 and match.sha256 != digest:
            status = "flagged_near_duplicate"
            eligible = False
            near_of = match.sample_id
            distance = 0
            self.state.near_duplicate_count += 1
        record = self._build_record(
            item, payload, digest, phash, validation_status=status,
            rejection_reason="", eligible=eligible, near_of=near_of, distance=distance,
            width=checked.width, height=checked.height, image_format=checked.image_format,
        )
        relative = f"validated/{digest}.{checked.image_format.lower()}"
        try:
            write_bytes(self.project_root, self.v2_root, relative, payload)
        except PathIsolationError:
            self.state.status = "failed"
            self.checkpoint()
            raise
        record.local_path = relative
        self.manifest.add(record)
        if eligible:
            self.state.accepted_count += 1
            self.state.accepted_sha256.append(digest)
            self.dedup.remember(digest, phash, record.sample_id)
        self.state.processed_ids.append(identifier)
        self.state.last_processed_source_identifier = identifier
        self.checkpoint()
        return record

    def _build_record(
        self,
        item: WorkItem,
        payload: bytes,
        digest: str,
        phash: str,
        *,
        validation_status: str,
        rejection_reason: str,
        eligible: bool,
        duplicate_of: str = "",
        near_of: str = "",
        distance: int | None = None,
        width: int = 0,
        height: int = 0,
        image_format: str = "",
    ) -> SampleRecord:
        source = self.registry.get(item.image.source_id)
        return SampleRecord(
            sample_id=new_sample_id(),
            sha256=digest,
            phash=phash,
            source_id=item.image.source_id,
            dataset_name=source.dataset_name,
            source_image_id=item.image.source_image_id,
            source_url=item.image.source_url,
            local_path="",
            license_id=item.image.license_id,
            license_url=item.image.license_url,
            attribution=item.image.attribution,
            canonical_label=item.canonical_label,
            freshness_label=item.freshness_label,
            ood_group=item.ood_group,
            width=width,
            height=height,
            image_format=image_format,
            file_size_bytes=len(payload),
            validation_status=validation_status,
            rejection_reason=rejection_reason,
            acquisition_timestamp=utc_now(),
            source_label=item.image.class_name_at_source,
            phash_distance=distance,
            near_duplicate_of=near_of,
            duplicate_of_sha256=duplicate_of,
            eligible_for_target=eligible,
        )

    def run(self, items: list[WorkItem]) -> JobState:
        if self.state.status == "failed":
            return self.state
        self.state.status = "running"
        self.checkpoint()
        for item in items:
            if self.pause_requested:
                self.state.status = "paused"
                self.checkpoint()
                return self.state
            try:
                self.process(item)
            except RuntimeError:
                return self.state
            if self.state.status == "failed":
                return self.state
        self.state.status = "completed"
        self.checkpoint()
        return self.state
