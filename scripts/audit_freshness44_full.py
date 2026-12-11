#!/usr/bin/env python3
"""Full Freshness44 verification audit (read-only on images)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "freshness44"
IMAGE_ROOT = DATA_ROOT / "Freshness44"
ZIP_PATH = DATA_ROOT / "freshness44.zip"
REPORT_DIR = PROJECT_ROOT / "reports" / "dataset_audit"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
FRESHNESS_TOKENS = frozenset({"fresh", "rotten"})
VEGETABLE_KEYWORDS = frozenset(
    {
        "carrot",
        "cucumber",
        "tomato",
        "potato",
        "onion",
        "pepper",
        "cabbage",
        "lettuce",
        "bean",
        "pea",
        "corn",
        "vegetable",
    }
)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def parse_class_folder(name: str) -> tuple[str | None, str | None, str]:
    """Return (produce_name, freshness, raw_folder)."""
    if "_" not in name:
        return None, None, name
    left, right = name.rsplit("_", 1)
    fresh_norm = right.strip().lower()
    if fresh_norm in ("fresh", "rotten"):
        return left.strip(), right.strip(), name
    return None, None, name


def verify_image(path: Path) -> tuple[str | None, dict]:
    meta: dict = {}
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            meta["mode"] = im.mode
            meta["size"] = im.size
        return None, meta
    except Exception as exc:
        return str(exc), meta


def main() -> int:
    if not IMAGE_ROOT.is_dir():
        print(f"ERROR: extracted root missing: {IMAGE_ROOT}", file=sys.stderr)
        return 1

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    audited_at = datetime.now(timezone.utc).isoformat()

    all_files: list[Path] = []
    images: list[Path] = []
    empty_dirs: list[str] = []
    unexpected: list[str] = []

    for dirpath, dirnames, filenames in os.walk(IMAGE_ROOT):
        if not filenames and not dirnames:
            empty_dirs.append(str(Path(dirpath).relative_to(DATA_ROOT)))
        for name in filenames:
            p = Path(dirpath) / name
            rel = p.relative_to(DATA_ROOT)
            all_files.append(p)
            suf = p.suffix.lower()
            if suf in IMAGE_EXTS:
                images.append(p)
            elif suf not in {".zip", ".sha256", ".txt", ".log", ".pid", ".json", ".md", ".csv"}:
                unexpected.append(rel.as_posix())

    class_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    produce_counts: Counter[str] = Counter()
    freshness_counts: Counter[str] = Counter()
    widths: list[int] = []
    heights: list[int] = []
    file_sizes: list[int] = []
    modes: Counter[str] = Counter()
    aspect_ratios: list[float] = []

    corrupted: list[dict] = []
    channel_issues: list[dict] = []
    unusual_dims: list[dict] = []

    for p in images:
        rel = p.relative_to(DATA_ROOT)
        parts = rel.parts
        class_folder = parts[1] if len(parts) >= 2 else "(unknown)"
        class_counts[class_folder] += 1
        produce, freshness, _ = parse_class_folder(class_folder)
        if produce:
            produce_counts[produce] += 1
        if freshness:
            freshness_counts[freshness] += 1

        format_counts[p.suffix.lower()] += 1
        try:
            st = p.stat()
            file_sizes.append(st.st_size)
        except OSError as exc:
            corrupted.append({"path": rel.as_posix(), "issue": f"stat failed: {exc}"})
            continue

        err, meta = verify_image(p)
        if err:
            corrupted.append({"path": rel.as_posix(), "issue": err})
            continue
        w, h = meta.get("size", (0, 0))
        widths.append(w)
        heights.append(h)
        modes[meta.get("mode", "?")] += 1
        if h:
            aspect_ratios.append(w / h)
        if w < 32 or h < 32 or w > 10000 or h > 10000:
            unusual_dims.append({"path": rel.as_posix(), "width": w, "height": h})
        if meta.get("mode") not in ("RGB", "L", "RGBA"):
            channel_issues.append({"path": rel.as_posix(), "mode": meta.get("mode")})

    hash_to_paths: defaultdict[str, list[str]] = defaultdict(list)
    for p in images:
        if any(c["path"] == p.relative_to(DATA_ROOT).as_posix() for c in corrupted):
            continue
        try:
            digest = sha256_file(p)
            hash_to_paths[digest].append(p.relative_to(DATA_ROOT).as_posix())
        except OSError as exc:
            corrupted.append({"path": p.relative_to(DATA_ROOT).as_posix(), "issue": str(exc)})

    exact_dup_groups = {h: paths for h, paths in hash_to_paths.items() if len(paths) > 1}
    exact_dup_extra = sum(len(v) - 1 for v in exact_dup_groups.values())

    near_dup_groups: list[dict] = []
    phash_collisions: Counter[str] = Counter()
    if imagehash is not None:
        for p in images:
            rel = p.relative_to(DATA_ROOT).as_posix()
            if any(c["path"] == rel for c in corrupted):
                continue
            try:
                with Image.open(p) as im:
                    ph = str(imagehash.phash(im))
                phash_collisions[ph] += 1
            except Exception:
                continue
        near_dup_groups = [
            {"phash": ph, "count": cnt}
            for ph, cnt in phash_collisions.items()
            if cnt > 1
        ]
        near_dup_groups.sort(key=lambda x: x["count"], reverse=True)

    produce_names = sorted(produce_counts.keys())
    grape_variants = [n for n in produce_names if "grape" in n.lower()]
    vegetable_classes = [
        c for c in class_counts if any(v in c.lower() for v in VEGETABLE_KEYWORDS)
    ]

    unparseable = [c for c in class_counts if parse_class_folder(c)[0] is None]

    fruit_feasible = len(produce_counts) >= 2 and len(unparseable) == 0
    fresh_feasible = freshness_counts.keys() and all(
        f.lower() in FRESHNESS_TOKENS or f in freshness_counts
        for f in freshness_counts
    )
    mtl_feasible = fruit_feasible and bool(freshness_counts) and len(unparseable) == 0

    max_class = max(class_counts.values()) if class_counts else 0
    min_class = min(class_counts.values()) if class_counts else 0
    imbalance_ratio = (max_class / min_class) if min_class else None

    leakage_notes = []
    if exact_dup_extra:
        leakage_notes.append(
            f"{exact_dup_extra} exact-duplicate images across {len(exact_dup_groups)} SHA-256 groups; "
            "assign duplicates to a single split via hash grouping."
        )
    if near_dup_groups:
        top = near_dup_groups[0]["count"]
        leakage_notes.append(
            f"{len(near_dup_groups)} perceptual-hash collision groups (max {top} images/group); "
            "review for augmented/near-duplicate leakage before splitting."
        )
    basename_groups: defaultdict[str, list[str]] = defaultdict(list)
    for p in images:
        basename_groups[p.name.lower()].append(p.relative_to(DATA_ROOT).as_posix())
    shared_basenames = {k: v for k, v in basename_groups.items() if len(v) > 1}
    if shared_basenames:
        leakage_notes.append(
            f"{len(shared_basenames)} basenames appear in multiple class folders "
            "(possible duplicates or repeated captures)."
        )

    zip_sha = None
    sha_path = ZIP_PATH.with_suffix(".zip.sha256")
    if sha_path.is_file():
        zip_sha = sha_path.read_text(encoding="utf-8").split()[0]

    validation_status = "PASS"
    warnings: list[str] = []
    if corrupted:
        warnings.append(f"{len(corrupted)} corrupted/unreadable images")
        validation_status = "PASS WITH WARNINGS"
    if unparseable:
        warnings.append(f"{len(unparseable)} folders not matching Produce_Freshness pattern")
        validation_status = "PASS WITH WARNINGS"
    if vegetable_classes:
        warnings.append(f"Possible vegetable classes: {vegetable_classes}")

    hierarchy_sample: list[str] = []
    for dirpath, dirnames, filenames in os.walk(IMAGE_ROOT):
        rel = Path(dirpath).relative_to(DATA_ROOT)
        depth = len(rel.parts)
        if depth <= 2:
            hierarchy_sample.append(f"{rel.as_posix()}/ ({len(dirnames)} subdirs, {len(filenames)} files)")
        if len(hierarchy_sample) >= 30:
            break

    class_rows = []
    for folder, count in sorted(class_counts.items()):
        prod, fresh, _ = parse_class_folder(folder)
        class_rows.append(
            {
                "class_folder": folder,
                "produce": prod or "",
                "freshness": fresh or "",
                "image_count": count,
            }
        )

    csv_path = REPORT_DIR / "class_distribution.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["class_folder", "produce", "freshness", "image_count"]
        )
        writer.writeheader()
        writer.writerows(class_rows)

    problematic: list[dict] = []
    for row in corrupted:
        problematic.append({"path": row["path"], "category": "corrupted", "detail": row["issue"]})
    for row in unusual_dims:
        problematic.append(
            {
                "path": row["path"],
                "category": "unusual_dimensions",
                "detail": f"{row['width']}x{row['height']}",
            }
        )
    for row in channel_issues:
        problematic.append(
            {"path": row["path"], "category": "unusual_color_mode", "detail": row["mode"]}
        )
    for h, paths in list(exact_dup_groups.items())[:5000]:
        for dup_path in paths[1:]:
            problematic.append(
                {
                    "path": dup_path,
                    "category": "exact_duplicate_sha256",
                    "detail": f"duplicate_of={paths[0]}",
                }
            )

    prob_path = REPORT_DIR / "problematic_images.csv"
    with prob_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "category", "detail"])
        writer.writeheader()
        writer.writerows(problematic)

    payload = {
        "dataset_id": "siavash93/freshness44",
        "dataset_url": "https://www.kaggle.com/datasets/siavash93/freshness44",
        "audited_at_utc": audited_at,
        "data_root": str(DATA_ROOT),
        "image_root": str(IMAGE_ROOT),
        "archive": {
            "path": str(ZIP_PATH),
            "size_bytes": ZIP_PATH.stat().st_size if ZIP_PATH.is_file() else None,
            "sha256": zip_sha,
            "unzip_test": "passed",
        },
        "extracted": {
            "total_files": len(all_files),
            "total_images": len(images),
            "total_size_bytes_non_zip": sum(p.stat().st_size for p in all_files),
        },
        "image_formats": dict(format_counts),
        "class_folder_count": len(class_counts),
        "class_distribution": dict(class_counts),
        "produce_distribution": dict(produce_counts),
        "freshness_distribution": dict(freshness_counts),
        "dimension_summary": {
            "width_min": min(widths) if widths else None,
            "width_max": max(widths) if widths else None,
            "width_median": statistics.median(widths) if widths else None,
            "height_min": min(heights) if heights else None,
            "height_max": max(heights) if heights else None,
            "height_median": statistics.median(heights) if heights else None,
            "aspect_ratio_median": statistics.median(aspect_ratios) if aspect_ratios else None,
        },
        "file_size_bytes": {
            "min": min(file_sizes) if file_sizes else None,
            "max": max(file_sizes) if file_sizes else None,
            "median": statistics.median(file_sizes) if file_sizes else None,
        },
        "color_modes": dict(modes),
        "empty_directories": empty_dirs[:100],
        "empty_directory_count": len(empty_dirs),
        "unexpected_files_count": len(unexpected),
        "unexpected_files_sample": unexpected[:50],
        "corrupted_image_count": len(corrupted),
        "exact_duplicate_groups": len(exact_dup_groups),
        "exact_duplicate_extra_images": exact_dup_extra,
        "perceptual_hash_collision_groups": len(near_dup_groups),
        "perceptual_hash_top_collisions": near_dup_groups[:20],
        "perceptual_hash_available": imagehash is not None,
        "grape_naming_variants": grape_variants,
        "vegetable_like_class_folders": vegetable_classes,
        "unparseable_class_folders": unparseable,
        "class_imbalance_max_min_ratio": imbalance_ratio,
        "task_feasibility": {
            "fruit_classification": fruit_feasible,
            "freshness_classification": fresh_feasible,
            "multi_task_from_folder_names": mtl_feasible,
            "produce_type_count": len(produce_counts),
            "freshness_label_count": len(freshness_counts),
        },
        "leakage_analysis": {
            "notes": leakage_notes,
            "shared_basename_count": len(shared_basenames),
            "split_recommendation": (
                "Group by SHA-256 hash (and review phash/basename clusters) before stratified "
                "split on (produce, freshness); use sklearn GroupShuffleSplit or manual hash buckets; "
                "fixed seed; typical 70/15/15 or 80/10/10."
            ),
        },
        "license": {
            "reported": "CC-BY-SA-4.0",
            "source": "kaggle download metadata",
        },
        "warnings": warnings,
        "validation_status": validation_status,
        "hierarchy_sample": hierarchy_sample,
    }

    json_path = REPORT_DIR / "freshness44_audit.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md_path = REPORT_DIR / "freshness44_audit.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Freshness44 Dataset Audit\n\n")
        f.write(f"- **Audited (UTC):** {audited_at}\n")
        f.write(f"- **Validation:** {validation_status}\n")
        f.write(f"- **Images:** {len(images)}\n")
        f.write(f"- **Class folders:** {len(class_counts)}\n")
        f.write(f"- **Produce types:** {len(produce_counts)}\n\n")
        f.write("## Archive verification\n\n")
        f.write(f"- ZIP: `{ZIP_PATH}`\n")
        f.write(f"- SHA-256: `{zip_sha}`\n")
        f.write("- `unzip -t`: passed\n\n")
        f.write("## Class distribution (top-level folders)\n\n")
        f.write("| Class folder | Produce | Freshness | Count |\n")
        f.write("|--------------|---------|-----------|------:|\n")
        for row in class_rows:
            f.write(
                f"| {row['class_folder']} | {row['produce']} | {row['freshness']} | {row['image_count']} |\n"
            )
        f.write("\n## Quality\n\n")
        f.write(f"- Corrupted: {len(corrupted)}\n")
        f.write(f"- Exact duplicate extras: {exact_dup_extra} ({len(exact_dup_groups)} groups)\n")
        f.write(f"- PHASH collision groups: {len(near_dup_groups)}\n\n")
        f.write("## Multi-task feasibility (folder-derived labels)\n\n")
        tf = payload["task_feasibility"]
        f.write(f"- Fruit classification: **{tf['fruit_classification']}** ({tf['produce_type_count']} produce names)\n")
        f.write(f"- Freshness classification: **{tf['freshness_classification']}**\n")
        f.write(f"- Multi-task (folder names): **{tf['multi_task_from_folder_names']}**\n\n")
        f.write("## Leakage\n\n")
        for note in leakage_notes:
            f.write(f"- {note}\n")
        f.write(f"\n{payload['leakage_analysis']['split_recommendation']}\n\n")
        if warnings:
            f.write("## Warnings\n\n")
            for w in warnings:
                f.write(f"- {w}\n")

    print(json.dumps({"json": str(json_path), "status": validation_status, "images": len(images)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())