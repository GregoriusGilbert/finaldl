"""Phase 17B pilot acquisition. Stops at 100 accepted images per class and 300 overall.

This script uses the Phase 17A collector. It does not train a model and does not write embeddings.
"""

import argparse
import csv
import hashlib
import io
import json
import struct
import zlib
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from foodguard.v2.collector.adapters.local_files import LocalFileAdapter
from foodguard.v2.collector.jobs import CollectorJob, JobConfig, WorkItem
from foodguard.v2.collector.manifest import ManifestStore, load_canonical_labels
from foodguard.v2.collector.models import SourceImage, SourceRecord
from foodguard.v2.collector.registry import SourceRegistry
from foodguard.v2.collector.storage import ensure_v2_tree

PROJECT = Path(__file__).resolve().parents[1]
V2_ROOT = PROJECT / "data" / "v2"
TAXONOMY = PROJECT / "reports" / "v2" / "phase16b_approved_taxonomy.csv"
MANIFEST_PATH = V2_ROOT / "manifests" / "phase17b_pilot.jsonl"
JOB_INDEX_PATH = V2_ROOT / "metadata" / "phase17b_jobs.json"
BASELINE_PATH = V2_ROOT / "metadata" / "phase17b_v1_baseline.json"
PILOT_CAP = 100
TOTAL_CAP = 300
MIN_SIDE = 224

FRESHNESS44 = SourceRecord(
    source_id="freshness44",
    dataset_name="Freshness44",
    provider="Siavash93",
    source_url="https://www.kaggle.com/datasets/siavash93/freshness44",
    license_id="CC-BY-SA-4.0",
    license_url="https://creativecommons.org/licenses/by-sa/4.0/legalcode",
    attribution=(
        "Freshness44 by Siavash93. "
        "https://www.kaggle.com/datasets/siavash93/freshness44. "
        "CC BY-SA 4.0."
    ),
    commercial_use_allowed=True,
    derivatives_allowed=True,
    redistribution_allowed=True,
    local_caching_allowed=True,
    verification_status="verified",
    verification_date="2026-12-11",
    notes=(
        "Kaggle dataset metadata API returned licenseName CC BY-SA 4.0 on 2026-12-11. "
        "Local files are read and copied. V1 files are not modified. "
        "ShareAlike applies if an adaptation is redistributed. "
        "The dataset is a merge of five upstream sets. Kaggle does not publish a separate license per file."
    ),
    acquisition_method="read-only local copy of data/raw/freshness44",
    class_names=("Apple",),
)

DRAGON_FRUIT = SourceRecord(
    source_id="mendeley-dragonfruit-2jpzbx8tm6",
    dataset_name="Dragon Fruit Maturity Detection and Quality Grading Dataset",
    provider="Tania Khatun and coauthors",
    source_url="https://data.mendeley.com/datasets/2jpzbx8tm6/1",
    license_id="CC-BY-4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/legalcode",
    attribution=(
        "Khatun, Tania et al. Dragon Fruit Maturity Detection and Quality Grading Dataset. "
        "Mendeley Data, V1, 2023. doi:10.17632/2jpzbx8tm6.1. CC BY 4.0."
    ),
    commercial_use_allowed=True,
    derivatives_allowed=True,
    redistribution_allowed=True,
    local_caching_allowed=True,
    verification_status="verified",
    verification_date="2026-12-11",
    notes=(
        "DataCite record for doi:10.17632/2jpzbx8tm6.1 identifies CC BY 4.0. "
        "Only the raw, non-augmented split is used. "
        "Bytes were downloaded from the public Hugging Face raw parquet that cites this DOI. "
        "Maturity labels are not Fresh/Rotten labels."
    ),
    acquisition_method="documented parquet download of the raw split",
    class_names=("Dragon Fruit",),
)

JACKFRUIT = SourceRecord(
    source_id="kaggle-jackfruit-shapes-set1",
    dataset_name="Jackfruit Fruit Shapes Set1",
    provider="Sridhar Gutam",
    source_url="https://www.kaggle.com/datasets/sridhargutam/jackfruit-fruit-shapes-set1",
    license_id="CC-BY-4.0",
    license_url="https://creativecommons.org/licenses/by/4.0/legalcode",
    attribution=(
        "Jackfruit Fruit Shapes Set1 by Sridhar Gutam. "
        "https://www.kaggle.com/datasets/sridhargutam/jackfruit-fruit-shapes-set1. "
        "CC BY 4.0."
    ),
    commercial_use_allowed=True,
    derivatives_allowed=True,
    redistribution_allowed=True,
    local_caching_allowed=True,
    verification_status="verified",
    verification_date="2026-12-11",
    notes=(
        "Kaggle dataset metadata API returned Attribution 4.0 International (CC BY 4.0) "
        "and creator Sridhar Gutam on 2026-12-11. "
        "The public dataset download API returned the zip. "
        "Kaggle publishes one dataset license, not a separate license per image."
    ),
    acquisition_method="Kaggle public dataset download API",
    class_names=("Jackfruit",),
)

AUGMENTED_NAME_PARTS = (
    "rotated_by_",
    "vertical_flip",
    "horizontal_flip",
    "translation_",
)
BASELINE_FILES = (
    "app/streamlit_app.py",
    "foodguard/validate.py",
    "foodguard/config.py",
    "foodguard/data.py",
    "reports/dataset_preparation/label_mapping.json",
    "data/splits/freshness44/train.csv",
    "data/splits/freshness44/validation.csv",
    "data/splits/freshness44/test.csv",
    "outputs/experiments/efficientnet_b0/best.pt",
)
DRAGON_LABELS = {0: "Immature Dragon Fruit", 1: "Mature Dragon Fruit"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_baseline() -> None:
    if BASELINE_PATH.exists():
        return
    payload = {
        relative: sha256_file(PROJECT / relative)
        for relative in BASELINE_FILES
        if (PROJECT / relative).is_file()
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    BASELINE_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def check_baseline() -> list[str]:
    if not BASELINE_PATH.exists():
        return ["baseline file is missing"]
    expected = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    changed = []
    for relative, digest in expected.items():
        path = PROJECT / relative
        if not path.is_file() or sha256_file(path) != digest:
            changed.append(relative)
    return changed


def take_spaced(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if count <= 0 or not rows:
        return []
    if len(rows) <= count:
        return list(rows)
    step = (len(rows) - 1) / (count - 1)
    return [rows[int(round(index * step))] for index in range(count)]


def image_header(payload: bytes) -> tuple[int, int, str] | None:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            image_format = image.format or ""
            width, height = image.size
    except (OSError, ValueError, SyntaxError):
        return None
    if image_format not in {"JPEG", "PNG"} or width < MIN_SIDE or height < MIN_SIDE:
        return None
    return width, height, image_format


def apple_candidates(limit_per_freshness: int) -> tuple[list[tuple[str, Path, str]], dict[str, int]]:
    rows: list[dict[str, str]] = []
    for name in ("train.csv", "validation.csv", "test.csv"):
        with (PROJECT / "data" / "splits" / "freshness44" / name).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row["produce_label"] == "Apple" and row["sample_status"] == "eligible":
                    rows.append(row)
    stats = {
        "manifest_rows": len(rows),
        "below_minimum_resolution": 0,
        "augmented_name_skipped": 0,
        "missing_file": 0,
        "submitted_candidates": 0,
    }
    grouped: dict[str, list[dict[str, str]]] = {"fresh": [], "rotten": []}
    for row in rows:
        path = PROJECT / row["image_path"]
        if not path.is_file():
            stats["missing_file"] += 1
            continue
        if any(part in path.name for part in AUGMENTED_NAME_PARTS):
            stats["augmented_name_skipped"] += 1
            continue
        freshness = row["freshness_label"].strip().lower()
        if freshness not in grouped:
            continue
        try:
            with Image.open(path) as image:
                width, height = image.size
                image_format = image.format
        except (OSError, ValueError, SyntaxError):
            stats["below_minimum_resolution"] += 1
            continue
        if image_format not in {"JPEG", "PNG"} or width < MIN_SIDE or height < MIN_SIDE:
            stats["below_minimum_resolution"] += 1
            continue
        grouped[freshness].append(row)
    selected: list[tuple[str, Path, str]] = []
    fresh_rows = take_spaced(sorted(grouped["fresh"], key=lambda item: item["image_path"]), limit_per_freshness)
    rotten_rows = take_spaced(sorted(grouped["rotten"], key=lambda item: item["image_path"]), limit_per_freshness)
    for index in range(max(len(fresh_rows), len(rotten_rows))):
        if index < len(fresh_rows):
            row = fresh_rows[index]
            selected.append((row["image_path"], PROJECT / row["image_path"], "fresh"))
        if index < len(rotten_rows):
            row = rotten_rows[index]
            selected.append((row["image_path"], PROJECT / row["image_path"], "rotten"))
    stats["submitted_candidates"] = len(selected)
    stats["fresh_pool"] = len(grouped["fresh"])
    stats["rotten_pool"] = len(grouped["rotten"])
    return selected, stats


def extract_dragonfruit(limit_per_label: int = 160) -> list[tuple[str, Path, str]]:
    parquet_path = V2_ROOT / "temporary" / "dragonfruit" / "raw-train.parquet"
    if not parquet_path.is_file() or parquet_path.stat().st_size < 1_000_000:
        raise FileNotFoundError(f"Dragon fruit parquet is not ready: {parquet_path}")
    destination = V2_ROOT / "raw" / "dragonfruit"
    destination.mkdir(parents=True, exist_ok=True)
    kept: dict[int, list[tuple[str, bytes]]] = {0: [], 1: []}
    seen = {0: 0, 1: 0}
    parquet = pq.ParquetFile(parquet_path)
    for batch in parquet.iter_batches(batch_size=16):
        table = batch.to_pydict()
        images = table["image"]
        labels = table["label"]
        for image_value, label_value in zip(images, labels):
            label = int(label_value)
            if label not in DRAGON_LABELS:
                continue
            index = seen[label]
            seen[label] += 1
            if index % 8 != 0 or len(kept[label]) >= limit_per_label:
                continue
            payload = image_value["bytes"] if isinstance(image_value, dict) else bytes(image_value)
            if image_header(payload) is None:
                continue
            image_id = f"raw/{DRAGON_LABELS[label]}/{index:05d}"
            kept[label].append((image_id, payload))
    selected: list[tuple[str, Path, str]] = []
    for label, items in kept.items():
        for image_id, payload in items:
            suffix = "png" if payload.startswith(b"\x89PNG") else "jpg"
            relative = Path("raw") / "dragonfruit" / f"{label}-{image_id.split('/')[-1]}.{suffix}"
            target = V2_ROOT / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            selected.append((image_id, target, DRAGON_LABELS[label]))
    return selected


def _zip_members(archive_path: Path, limit: int) -> list[tuple[str, int, int, int]]:
    """Return complete local members inside the first `limit` bytes.

    A partial Kaggle zip has no central directory yet. Members are deflate
    streams with ZIP64 sizes. Incomplete trailing members are ignored.
    """
    members: list[tuple[str, int, int, int]] = []
    with archive_path.open("rb") as handle:
        while handle.tell() + 30 <= limit:
            header = handle.read(30)
            if len(header) < 30 or header[:4] != b"PK\x03\x04":
                break
            _version, _flag, method, _time, _date, _crc, compressed, uncompressed, name_length, extra_length = struct.unpack(
                "<HHHHHIIIHH", header[4:],
            )
            name = handle.read(name_length).decode("utf-8", "replace")
            extra = handle.read(extra_length)
            if compressed == 0xFFFFFFFF or uncompressed == 0xFFFFFFFF:
                cursor = 0
                index = 0
                while index + 4 <= len(extra):
                    header_id, header_size = struct.unpack_from("<HH", extra, index)
                    chunk = extra[index + 4:index + 4 + header_size]
                    index += 4 + header_size
                    if header_id != 1:
                        continue
                    if uncompressed == 0xFFFFFFFF:
                        uncompressed = struct.unpack_from("<Q", chunk, cursor)[0]
                        cursor += 8
                    if compressed == 0xFFFFFFFF:
                        compressed = struct.unpack_from("<Q", chunk, cursor)[0]
                        cursor += 8
            data_start = handle.tell()
            data_end = data_start + compressed
            if data_end > limit:
                break
            handle.seek(data_end)
            if Path(name).suffix.lower() in {".jpg", ".jpeg", ".png"} and ".." not in Path(name).parts:
                members.append((name, data_start, compressed, method))
    return members


def _inflate_member(archive_path: Path, data_start: int, compressed: int, method: int) -> bytes:
    with archive_path.open("rb") as handle:
        handle.seek(data_start)
        payload = handle.read(compressed)
    if method == 0:
        return payload
    if method == 8:
        return zlib.decompress(payload, -15)
    raise ValueError(f"Unsupported zip method {method}.")


def extract_jackfruit(limit: int = 180) -> list[tuple[str, Path, str]]:
    archive_path = V2_ROOT / "temporary" / "jackfruit" / "jackfruit-fruit-shapes-set1.zip"
    if not archive_path.is_file() or archive_path.stat().st_size < 50_000_000:
        raise FileNotFoundError(f"Jackfruit archive is not ready: {archive_path}")
    destination_root = V2_ROOT / "raw" / "jackfruit"
    destination_root.mkdir(parents=True, exist_ok=True)
    # Leave the tail unread. A live download may still be appending there.
    safe_end = max(0, archive_path.stat().st_size - 8_000_000)
    members = _zip_members(archive_path, safe_end)
    if len(members) < 20:
        raise RuntimeError(f"Only {len(members)} complete Jackfruit images are in the downloaded prefix.")
    # Camera names are IMG_YYYYMMDD_HHMMSS. Keep one frame per 30-second burst.
    buckets: dict[str, tuple[str, int, int, int]] = {}
    for member in members:
        name = Path(member[0]).stem
        parts = name.split("_")
        bucket = name
        if len(parts) >= 3 and parts[-1].isdigit() and len(parts[-1]) >= 4:
            bucket = f"{parts[-2]}_{parts[-1][:4]}"
        buckets.setdefault(bucket, member)
    ordered = [buckets[key] for key in sorted(buckets)]
    if len(ordered) > limit:
        ordered = [
            ordered[int(round(index * (len(ordered) - 1) / (limit - 1)))]
            for index in range(limit)
        ]
    selected: list[tuple[str, Path, str]] = []
    seen: set[str] = set()
    for name, data_start, compressed, method in ordered:
        if name in seen:
            continue
        seen.add(name)
        payload = _inflate_member(archive_path, data_start, compressed, method)
        if image_header(payload) is None:
            continue
        target = destination_root / Path(name).name
        if destination_root.resolve() not in target.resolve().parents:
            raise ValueError(f"Refusing zip member outside raw/jackfruit: {name}")
        if not target.exists():
            target.write_bytes(payload)
        selected.append((name, target, Path(name).stem))
    return selected


def load_manifest(labels: tuple[str, ...]) -> ManifestStore:
    store = ManifestStore(MANIFEST_PATH, labels)
    store.load()
    return store


def accepted_count(store: ManifestStore, label: str | None = None) -> int:
    return sum(
        1
        for record in store.records
        if record.eligible_for_target and record.validation_status == "accepted"
        and (label is None or record.canonical_label == label)
    )


def job_for(
    label: str,
    manifest: ManifestStore,
    registry: SourceRegistry,
    source_ids: list[str],
) -> CollectorJob:
    ensure_v2_tree(PROJECT, V2_ROOT)
    index = {}
    if JOB_INDEX_PATH.exists():
        index = json.loads(JOB_INDEX_PATH.read_text(encoding="utf-8"))
    job_id = index.get(label)
    if job_id:
        return CollectorJob.load(PROJECT, V2_ROOT, job_id, manifest, registry)
    job = CollectorJob.create(
        PROJECT,
        V2_ROOT,
        manifest,
        registry,
        JobConfig(
            source_ids=source_ids,
            target_classes=[label],
            per_class_target=PILOT_CAP,
        ),
    )
    index[label] = job.state.job_id
    JOB_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    JOB_INDEX_PATH.write_text(json.dumps(index, indent=2, sort_keys=True), encoding="utf-8")
    return job


def run_candidates(
    label: str,
    candidates: list[tuple[str, Path, str]],
    record: SourceRecord,
    root: Path,
    manifest: ManifestStore,
    registry: SourceRegistry,
) -> None:
    prepared: list[tuple[str, Path, str, str | None]] = []
    for image_id, path, marker in candidates:
        if label == "Apple":
            prepared.append((image_id, path, path.parent.name, marker))
        else:
            prepared.append((image_id, path, marker, None))
    images = {image_id: (path, source_label) for image_id, path, source_label, _freshness in prepared}
    adapter = LocalFileAdapter(record, root, images)
    listed = {image.source_image_id: image for image in adapter.list_images()}
    job = job_for(label, manifest, registry, [record.source_id])
    for image_id, _path, source_label, freshness in prepared:
        if accepted_count(manifest, label) >= PILOT_CAP:
            break
        if accepted_count(manifest) >= TOTAL_CAP:
            break
        image = listed[image_id]
        image = SourceImage(
            source_id=image.source_id,
            source_image_id=image.source_image_id,
            source_url=image.source_url,
            class_name_at_source=source_label,
            license_id=image.license_id,
            license_url=image.license_url,
            attribution=image.attribution,
        )
        item = WorkItem(
            image=image,
            canonical_label=label,
            freshness_label=freshness,
            ood_group=None,
            fetch=lambda image_id=image_id: adapter.fetch(image_id),
        )
        job.process(item)
    if job.state.status != "failed":
        job.state.status = "completed"
        job.checkpoint()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Phase 17B three-class pilot.")
    parser.add_argument("--class-name", action="append", dest="class_names")
    args = parser.parse_args()
    selected = args.class_names or ["Apple", "Dragon Fruit", "Jackfruit"]
    ensure_v2_tree(PROJECT, V2_ROOT)
    write_baseline()
    labels = load_canonical_labels(TAXONOMY)
    manifest = load_manifest(labels)
    registry = SourceRegistry()
    registry.add(FRESHNESS44)
    registry.add(DRAGON_FRUIT)
    registry.add(JACKFRUIT)
    if "Apple" in selected:
        candidates, stats = apple_candidates(180)
        (V2_ROOT / "metadata").mkdir(parents=True, exist_ok=True)
        (V2_ROOT / "metadata" / "phase17b_apple_candidate_stats.json").write_text(
            json.dumps(stats, indent=2, sort_keys=True), encoding="utf-8",
        )
        run_candidates(
            "Apple", candidates, FRESHNESS44,
            PROJECT / "data" / "raw" / "freshness44", manifest, registry,
        )
    if "Dragon Fruit" in selected:
        candidates = extract_dragonfruit()
        run_candidates(
            "Dragon Fruit", candidates, DRAGON_FRUIT,
            V2_ROOT / "raw" / "dragonfruit", manifest, registry,
        )
    if "Jackfruit" in selected:
        candidates = extract_jackfruit()
        run_candidates(
            "Jackfruit", candidates, JACKFRUIT,
            V2_ROOT / "raw" / "jackfruit", manifest, registry,
        )
    changed = check_baseline()
    print(json.dumps({
        "accepted_total": accepted_count(manifest),
        "accepted_by_class": {
            label: accepted_count(manifest, label)
            for label in ("Apple", "Dragon Fruit", "Jackfruit")
        },
        "manifest_rows": len(manifest.records),
        "v1_changed": changed,
    }, indent=2))


if __name__ == "__main__":
    main()
