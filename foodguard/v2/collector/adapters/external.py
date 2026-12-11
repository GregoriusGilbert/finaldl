"""Placeholder for a later dataset adapter. Fetching is refused in Phase 17A."""

from foodguard.v2.collector.adapters.base import AcquisitionNotAuthorized
from foodguard.v2.collector.models import SourceImage, SourceRecord


class ExternalSourceAdapter:
    """Holds metadata only. It has no HTTP client and cannot download."""

    def __init__(self, record: SourceRecord) -> None:
        self._record = record

    def describe(self) -> SourceRecord:
        return self._record

    def list_images(self) -> tuple[SourceImage, ...]:
        return ()

    def fetch(self, source_image_id: str) -> bytes:
        raise AcquisitionNotAuthorized(
            f"External acquisition is not authorized for source '{self._record.source_id}' "
            f"image '{source_image_id}'."
        )
