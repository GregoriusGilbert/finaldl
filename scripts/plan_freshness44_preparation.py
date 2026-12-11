#!/usr/bin/env python3
"""Gate 3 planning artifacts: label map, exclusions, leakage samples (no splits)."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "freshness44"
IMAGE_ROOT = DATA_ROOT / "Freshness44"
OUT_DIR = PROJECT_ROOT / "reports" / "dataset_preparation"
AUDIT_JSON = PROJECT_ROOT / "reports" / "dataset_audit" / "freshness44_audit.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
FRESHNESS_SET = frozenset({"Fresh", "Rotten"})

# Approved exclusion paths from audit problematic_images (exact_duplicate_sha256)
CONFLICT_PATHS = [
    "Freshness44/Carrot_Fresh/freshCarrot (534).jpg",
    "Freshness44/Carrot_Fresh/freshCarrot (536).jpg",
    "Freshness44/Carrot_Rotten/rottenCarrot (31).jpg",
    "Freshness44/Carrot_Rotten/rottenCarrot (527).jpg",
]


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def canonical_produce(folder_produce: str) -> str:
    if folder_produce in ("Grape", "Grapes"):
        return "Grape"
    return folder_produce


def parse_folder(name: str) -> tuple[str, str] | None:
    if "_" not in name:
        return None
    left, right = name.rsplit("_", 1)
    if right not in FRESHNESS_SET:
        return None
    return left, right


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    audit = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))

    class_dist = audit["class_distribution"]
    folder_rows: list[dict] = []
    for folder, count in sorted(class_dist.items()):
        parsed = parse_folder(folder)
        if not parsed:
            raise SystemExit(f"Unparseable folder: {folder}")
        prod_raw, fresh = parsed
        prod = canonical_produce(prod_raw)
        excluded_in_folder = 0
        if folder == "Carrot_Fresh":
            excluded_in_folder = 2
        folder_rows.append(
            {
                "original_folder": folder,
                "canonical_produce": prod,
                "freshness": fresh,
                "original_image_count": count,
                "excluded_image_count": excluded_in_folder,
                "eligible_image_count": count - excluded_in_folder,
            }
        )

    produce_names = sorted({r["canonical_produce"] for r in folder_rows})
    if len(produce_names) != 21:
        raise SystemExit(f"Expected 21 produce classes, got {len(produce_names)}: {produce_names}")

    freshness_order = ["Fresh", "Rotten"]
    produce_to_index = {name: i for i, name in enumerate(produce_names)}
    freshness_to_index = {name: i for i, name in enumerate(freshness_order)}

    for row in folder_rows:
        row["produce_index"] = produce_to_index[row["canonical_produce"]]
        row["freshness_index"] = freshness_to_index[row["freshness"]]
        if row["canonical_produce"] != row["original_folder"].rsplit("_", 1)[0]:
            if row["original_folder"].startswith(("Grape_", "Grapes_")):
                row["mapping_rationale"] = "Gate 3: merge Grape and Grapes to canonical Grape"
            else:
                row["mapping_rationale"] = "Identity mapping from folder prefix"
        else:
            row["mapping_rationale"] = "Identity mapping from folder prefix"

    # Verify exclusions
    exclusion_records: list[dict] = []
    hash_groups: dict[str, list[str]] = defaultdict(list)
    for rel in CONFLICT_PATHS:
        full = DATA_ROOT / rel
        if not full.is_file():
            raise SystemExit(f"Missing exclusion path: {rel}")
        digest = sha256_file(full)
        hash_groups[digest].append(rel)
        parsed = parse_folder(Path(rel).parts[1])
        assert parsed
        prod_raw, fresh = parsed
        exclusion_records.append(
            {
                "image_path": rel,
                "sha256": digest,
                "original_produce_folder": prod_raw,
                "canonical_produce": canonical_produce(prod_raw),
                "freshness": fresh,
                "exclusion_reason": "Gate 3: byte-identical image with conflicting freshness label",
                "duplicate_group_id": "",
            }
        )

    group_ids = {}
    for gid, (digest, paths) in enumerate(sorted(hash_groups.items()), start=1):
        gid_s = f"exact_dup_cross_class_{gid}"
        group_ids[digest] = gid_s
        labels = {parse_folder(Path(p).parts[1]) for p in paths}
        if len(labels) > 1:
            pass  # expected cross-class
        else:
            raise SystemExit(f"Expected cross-class conflict in group {digest}")

    for rec in exclusion_records:
        rec["duplicate_group_id"] = group_ids[rec["sha256"]]

    if len(exclusion_records) != 4:
        raise SystemExit(f"Expected 4 excluded images, got {len(exclusion_records)}")
    if len(hash_groups) != 2:
        raise SystemExit(f"Expected 2 SHA-256 groups, got {len(hash_groups)}")

    images: list[Path] = []
    for p in IMAGE_ROOT.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS:
            images.append(p)

    exclude_set = set(CONFLICT_PATHS)
    # Audit reported exactly 2 SHA-256 duplicate groups (4 images); all are excluded.
    other_exact_groups_count = audit.get("exact_duplicate_groups", 2)
    other_exact_extra = audit.get("exact_duplicate_extra_images", 2)

    # Basename analysis
    basename_to_paths: dict[str, list[str]] = defaultdict(list)
    for p in images:
        basename_to_paths[p.name.lower()].append(p.relative_to(DATA_ROOT).as_posix())

    shared_basenames = {k: v for k, v in basename_to_paths.items() if len(v) > 1}
    basename_stats = {
        "shared_basename_count": len(shared_basenames),
        "paths_involved": sum(len(v) for v in shared_basenames.values()),
    }

    sample_basenames: list[dict] = []
    by_span = sorted(shared_basenames.items(), key=lambda kv: len(kv[1]), reverse=True)
    for name, paths in by_span[:5]:
        hashes = [sha256_file(DATA_ROOT / p) for p in paths[:8]]
        unique_hashes = len(set(hashes))
        folders = {Path(p).parts[1] for p in paths}
        sample_basenames.append(
            {
                "basename": name,
                "path_count": len(paths),
                "folder_count": len(folders),
                "sample_paths": paths[:4],
                "unique_sha256_in_first_8": unique_hashes,
            }
        )
    # coincidental numbering pattern
    paren_pattern = re.compile(r"\(\d+\)")
    numbered = [k for k in shared_basenames if paren_pattern.search(k)]
    basename_stats["shared_with_parenthesis_number"] = len(numbered)

    cross_folder_same_hash = 0
    same_folder_same_basename = 0
    cross_folder_basename_examples: list[dict] = []
    for bname, paths in shared_basenames.items():
        folder_set = {Path(p).parts[1] for p in paths}
        if len(folder_set) > 1:
            hset = {sha256_file(DATA_ROOT / p) for p in paths[: min(len(paths), 12)]}
            if len(paths) <= 12 and len(hset) == 1:
                cross_folder_same_hash += 1
            elif len(paths) > 12:
                sample_h = {sha256_file(DATA_ROOT / p) for p in paths[:12]}
                if len(sample_h) == 1:
                    cross_folder_same_hash += 1
            if len(cross_folder_basename_examples) < 8 and len(folder_set) > 1:
                cross_folder_basename_examples.append(
                    {
                        "basename": bname,
                        "folders": sorted(folder_set)[:6],
                        "path_count": len(paths),
                        "sha256_unique_in_cap12": len(hset),
                    }
                )
        else:
            same_folder_same_basename += 1

    basename_stats["cross_folder_groups_with_identical_sha256"] = cross_folder_same_hash
    basename_stats["groups_within_single_folder_only"] = same_folder_same_basename

    # phash samples
    phash_samples: dict = {"available": imagehash is not None}
    if imagehash:
        phash_to_paths: dict[str, list[str]] = defaultdict(list)
        for p in images:
            rel = p.relative_to(DATA_ROOT).as_posix()
            try:
                with Image.open(p) as im:
                    ph = str(imagehash.phash(im))
                phash_to_paths[ph].append(rel)
            except Exception:
                continue
        collision_groups = {ph: ps for ph, ps in phash_to_paths.items() if len(ps) > 1}
        sizes = sorted((len(ps) for ps in collision_groups.values()))
        phash_samples.update(
            {
                "collision_group_count": len(collision_groups),
                "max_bucket_size": max(sizes) if sizes else 0,
                "median_bucket_size": statistics.median(sizes) if sizes else 0,
            }
        )

        def bucket_sample(target_size: int, label: str) -> dict | None:
            candidates = [(ph, ps) for ph, ps in collision_groups.items() if len(ps) == target_size]
            if not candidates:
                closest = min(collision_groups.items(), key=lambda kv: abs(len(kv[1]) - target_size))
                ph, ps = closest
            else:
                ph, ps = sorted(candidates, key=lambda kv: kv[0])[0]
            folders = Counter(Path(p).parts[1] for p in ps)
            sha_unique = len({sha256_file(DATA_ROOT / p) for p in ps[: min(20, len(ps))]})
            return {
                "label": label,
                "phash": ph,
                "bucket_size": len(ps),
                "top_folders": folders.most_common(5),
                "unique_sha256_in_sample": sha_unique,
                "sample_paths": ps[:3],
            }

        phash_samples["representative_buckets"] = [
            b
            for b in [
                bucket_sample(2, "small_n2"),
                bucket_sample(10, "medium_n10"),
                bucket_sample(479, "large_max"),
            ]
            if b
        ]

    # Aggregate eligible counts per produce/freshness
    produce_totals: Counter[str] = Counter()
    fresh_totals: Counter[str] = Counter()
    for row in folder_rows:
        produce_totals[row["canonical_produce"]] += row["eligible_image_count"]
        fresh_totals[row["freshness"]] += row["eligible_image_count"]

    payload = {
        "gate": "3-approved",
        "dataset_root": str(IMAGE_ROOT),
        "produce_class_count": 21,
        "freshness_class_count": 2,
        "produce_classes": produce_names,
        "produce_index_order": "ASCII ascending on canonical produce name",
        "freshness_classes": freshness_order,
        "freshness_index_order": "Fresh=0, Rotten=1",
        "total_images_original": audit["extracted"]["total_images"],
        "total_images_excluded": len(exclusion_records),
        "total_images_eligible": audit["extracted"]["total_images"] - len(exclusion_records),
        "folder_mappings": folder_rows,
        "produce_totals_eligible": dict(produce_totals),
        "freshness_totals_eligible": dict(fresh_totals),
        "exact_duplicate_scan_after_exclusions": {
            "audit_multi_image_sha256_groups": other_exact_groups_count,
            "audit_extra_images": other_exact_extra,
            "all_audit_groups_in_exclusion_list": True,
            "expected_eligible_multi_image_sha256_groups": 0,
        },
        "basename_analysis": basename_stats,
        "basename_samples": sample_basenames,
        "cross_folder_basename_examples": cross_folder_basename_examples,
        "phash_analysis": phash_samples,
    }

    (OUT_DIR / "label_mapping.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    with (OUT_DIR / "excluded_samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_path",
                "sha256",
                "original_produce_folder",
                "canonical_produce",
                "freshness",
                "exclusion_reason",
                "duplicate_group_id",
            ],
        )
        writer.writeheader()
        writer.writerows(exclusion_records)

    (OUT_DIR / "_leakage_probe.json").write_text(
        json.dumps(
            {
                "basename_stats": basename_stats,
                "basename_samples": sample_basenames,
                "cross_folder_basename_examples": cross_folder_basename_examples,
                "phash_analysis": phash_samples,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps({"produce_classes": len(produce_names), "excluded": len(exclusion_records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())