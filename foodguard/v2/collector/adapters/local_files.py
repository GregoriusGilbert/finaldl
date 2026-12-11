"""Read-only adapter for files that are already on disk.

It never writes to the source path. The collector copies accepted bytes into data/v2.
"""

from pathlib import Path

from foodguard.v2.collector.models import SourceImage, SourceRecord


class LocalFileAdapter:
    """Serve bytes from registered files under one root directory."""

    def __init__(
        self,
        record: SourceRecord,
        root: Path,
        images: dict[str, tuple[Path, str]],
    ) -> None:
        self._record = record
        self._root = root.resolve()
        self._images: dict[str, tuple[Path, str]] = {}
        for image_id, (path, label) in images.items():
            resolved = self._checked_path(path)
            self._images[image_id] = (resolved, label)

    def describe(self) -> SourceRecord:
        return self._record

    def list_images(self) -> tuple[SourceImage, ...]:
        items = []
        for image_id, (_path, label) in self._images.items():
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
            path, _label = self._images[source_image_id]
        except KeyError as exc:
            raise KeyError(f"Local source has no image '{source_image_id}'.") from exc
        resolved = self._checked_path(path)
        return resolved.read_bytes()

    def _checked_path(self, path: Path) -> Path:
        resolved = path.resolve()
        if resolved != self._root and self._root not in resolved.parents:
            raise ValueError(f"Refusing to read outside {self._root}: {resolved}")
        if not resolved.is_file():
            raise ValueError(f"Local source file is missing: {resolved}")
        return resolved
