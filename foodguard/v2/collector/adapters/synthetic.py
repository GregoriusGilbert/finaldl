"""In-memory adapter for tests. It does not contact a network."""

from foodguard.v2.collector.models import SourceImage, SourceRecord


class SyntheticSourceAdapter:
    """Serves caller-provided bytes. Those bytes are created by the test, not downloaded."""

    def __init__(self, record: SourceRecord, images: dict[str, tuple[bytes, str]]) -> None:
        self._record = record
        self._images = dict(images)

    def describe(self) -> SourceRecord:
        return self._record

    def list_images(self) -> tuple[SourceImage, ...]:
        items = []
        for image_id, (_payload, label) in self._images.items():
            items.append(
                SourceImage(
                    source_id=self._record.source_id,
                    source_image_id=image_id,
                    source_url=self._record.source_url,
                    class_name_at_source=label,
                    license_id=self._record.license_id,
                    license_url=self._record.license_url,
                    attribution=self._record.attribution,
                )
            )
        return tuple(items)

    def fetch(self, source_image_id: str) -> bytes:
        try:
            payload, _label = self._images[source_image_id]
        except KeyError as exc:
            raise KeyError(f"Synthetic source has no image '{source_image_id}'.") from exc
        return payload
