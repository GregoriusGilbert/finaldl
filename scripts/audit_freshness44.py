#!/usr/bin/env python3
"""Audit Freshness44 dataset under data/raw/freshness44 (no mutation of images)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "freshness44"


@dataclass
class AuditResult:
    dataset_id: str
    dataset_url: str
    audited_at_utc: str
    data_root: str
    total_files: int
    total_image_files: int
    image_formats: dict[str, int]
    folder_structure_sample: list[str]
    class_labels_from_paths: dict[str, int]
    corrupted_images: list[str]
    duplicate_file_sha256: dict[str, list[str]]
    duplicate_count_groups: int
    duplicate_image_files: int
    size_bytes_on_disk: int
    task_support: dict
    license_verification: dict
    warnings: list[str]
    validation_status: str


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def infer_class_label(rel: Path) -> str:
    parts = rel.parts
    if len(parts) >= 2:
        return "/".join(parts[:-1])
    if len(parts) == 1:
        return "(root)"
    return "unknown"


def walk_data_root(root: Path) -> tuple[list[Path], list[Path], int]:
    all_files: list[Path] = []
    images: list[Path] = []
    total_size = 0
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            if name.endswith(".zip") and p.parent == root:
                continue
            try:
                total_size += p.stat().st_size
            except OSError:
                pass
            all_files.append(p)
            if p.suffix.lower() in IMAGE_EXTS:
                images.append(p)
    return all_files, images, total_size


def verify_image(path: Path) -> str | None:
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
        return None
    except Exception as exc:
        return str(exc)


def analyze_task_support(class_counts: dict[str, int], root: Path) -> dict:
    """Heuristically detect fruit vs freshness from path tokens (verified from files)."""
    fruits: set[str] = set()
    freshness_tokens: Counter[str] = Counter()
    for label in class_counts:
        lower = label.lower()
        for token in ("fresh", "rotten", "spoiled", "good", "bad"):
            if token in lower:
                freshness_tokens[token] += class_counts[label]
        for part in label.replace("\\", "/").split("/"):
            if part.lower() not in (
                "fresh",
                "rotten",
                "train",
                "test",
                "val",
                "validation",
                "images",
                "data",
                "",
            ):
                fruits.add(part.lower())

    unique_fruit_like = len(fruits)
    freshness_supported = sum(freshness_tokens.values()) > 0 or any(
        k in "".join(class_counts).lower() for k in ("fresh", "rotten")
    )
    fruit_supported = unique_fruit_like >= 2 or len(class_counts) >= 2

    return {
        "fruit_classification_supported": fruit_supported,
        "freshness_classification_supported": freshness_supported,
        "inferred_fruit_like_labels_count": unique_fruit_like,
        "inferred_fruit_samples": sorted(fruits)[:50],
        "freshness_path_tokens": dict(freshness_tokens),
        "notes": (
            "Derived from on-disk paths only; confirm 8 fruit classes against Kaggle metadata in README."
        ),
    }


def main() -> int:
    root = DATA_ROOT
    if not root.is_dir():
        print(f"ERROR: data root not found: {root}", file=sys.stderr)
        return 1

    all_files, images, size_bytes = walk_data_root(root)
    rel_images = [p.relative_to(root) for p in images]

    class_counts: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    corrupted: list[str] = []

    for p in images:
        rel = p.relative_to(root)
        class_counts[infer_class_label(rel)] += 1
        formats[p.suffix.lower()] += 1
        err = verify_image(p)
        if err:
            corrupted.append(f"{rel.as_posix()}: {err}")

    hash_to_paths: defaultdict[str, list[str]] = defaultdict(list)
    for p in images:
        try:
            digest = file_sha256(p)
            hash_to_paths[digest].append(p.relative_to(root).as_posix())
        except OSError as exc:
            corrupted.append(f"{p.relative_to(root).as_posix()}: hash failed: {exc}")

    dup_groups = {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}
    duplicate_image_files = sum(len(v) - 1 for v in dup_groups.values())

    structure_sample: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        depth = len(rel_dir.parts)
        if depth <= 3:
            structure_sample.append(
                f"{rel_dir.as_posix()}/ ({len(dirnames)} dirs, {len(filenames)} files)"
            )
        if len(structure_sample) >= 80:
            break

    license_info = {
        "source": "kaggle datasets download (CLI stdout)",
        "reported_license": "CC-BY-SA-4.0",
        "verified": "partial",
        "note": "License string observed at download time; confirm on dataset page.",
    }

    warnings: list[str] = []
    status = "PASS"
    if corrupted:
        warnings.append(f"{len(corrupted)} corrupted/unreadable images")
        status = "PASS WITH WARNINGS"
    if duplicate_image_files:
        warnings.append(f"{duplicate_image_files} duplicate images (content hash)")
    if not images:
        status = "FAIL"
        warnings.append("No images found under data root")

    task_support = analyze_task_support(dict(class_counts), root)

    result = AuditResult(
        dataset_id="siavash93/freshness44",
        dataset_url="https://www.kaggle.com/datasets/siavash93/freshness44",
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
        data_root=str(root),
        total_files=len(all_files),
        total_image_files=len(images),
        image_formats=dict(formats),
        folder_structure_sample=structure_sample,
        class_labels_from_paths=dict(class_counts),
        corrupted_images=corrupted[:500],
        duplicate_file_sha256={
            h: paths for h, paths in list(dup_groups.items())[:200]
        },
        duplicate_count_groups=len(dup_groups),
        duplicate_image_files=duplicate_image_files,
        size_bytes_on_disk=size_bytes,
        task_support=task_support,
        license_verification=license_info,
        warnings=warnings,
        validation_status=status,
    )

    out_dir = Path(__file__).resolve().parents[1] / "reports" / "dataset_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "freshness44_audit.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(asdict(result), f, indent=2)

    print(json.dumps({"wrote": str(out_path), "validation_status": status}, indent=2))
    return 0 if status != "FAIL" else 2


if __name__ == "__main__":
    raise SystemExit(main())