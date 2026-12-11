"""Records used by the V2 collector. Unknown permissions stay unset, not allowed."""

from dataclasses import asdict, dataclass, field
from typing import Any

from foodguard.v2.collector.config import METADATA_VERSION


@dataclass(frozen=True)
class SourceRecord:
    """One dataset source. Boolean permissions are tri-state: True, False, or unknown (None)."""

    source_id: str
    dataset_name: str
    provider: str
    source_url: str
    license_id: str
    license_url: str
    attribution: str
    commercial_use_allowed: bool | None
    derivatives_allowed: bool | None
    redistribution_allowed: bool | None
    local_caching_allowed: bool | None
    verification_status: str
    verification_date: str
    notes: str
    acquisition_method: str = ""
    class_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["class_names"] = list(self.class_names)
        return payload


@dataclass(frozen=True)
class SourceEligibility:
    eligible: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ImageValidation:
    accepted: bool
    rejection_reason: str
    width: int
    height: int
    image_format: str
    file_size_bytes: int
    validated_at: str
    rgb_convertible: bool


@dataclass(frozen=True)
class SourceImage:
    """Metadata for one image a source could later provide. Bytes are not included."""

    source_id: str
    source_image_id: str
    source_url: str
    class_name_at_source: str
    license_id: str
    license_url: str
    attribution: str


@dataclass
class SampleRecord:
    """One manifest row. metadata_version is the schema version."""

    sample_id: str
    sha256: str
    phash: str
    source_id: str
    dataset_name: str
    source_image_id: str
    source_url: str
    local_path: str
    license_id: str
    license_url: str
    attribution: str
    canonical_label: str | None
    freshness_label: str | None
    ood_group: str | None
    width: int
    height: int
    image_format: str
    file_size_bytes: int
    validation_status: str
    rejection_reason: str
    acquisition_timestamp: str
    metadata_version: str = METADATA_VERSION
    source_label: str = ""
    phash_distance: int | None = None
    near_duplicate_of: str = ""
    duplicate_of_sha256: str = ""
    eligible_for_target: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class JobState:
    job_id: str
    status: str
    config: dict[str, Any]
    source_ids: list[str]
    target_classes: list[str]
    per_class_target: int
    accepted_count: int = 0
    rejected_count: int = 0
    duplicate_count: int = 0
    near_duplicate_count: int = 0
    error_count: int = 0
    last_processed_source_identifier: str = ""
    accepted_sha256: list[str] = field(default_factory=list)
    processed_ids: list[str] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
