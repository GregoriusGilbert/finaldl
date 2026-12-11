"""Source adapter contract. External adapters must not download during Phase 17A."""

from typing import Protocol

from foodguard.v2.collector.models import SourceImage, SourceRecord


class AcquisitionNotAuthorized(RuntimeError):
    """Raised when code asks an external source for image bytes."""


class SourceAdapter(Protocol):
    def describe(self) -> SourceRecord:
        """Return the registry record for this source."""

    def list_images(self) -> tuple[SourceImage, ...]:
        """Return identifiers and metadata. This must not download pixels."""

    def fetch(self, source_image_id: str) -> bytes:
        """Return image bytes only when this adapter is explicitly allowed to do so."""
