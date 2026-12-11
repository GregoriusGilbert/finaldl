"""Leakage-safe Freshness44 train/val/test assignment (Gate 3 / Phase 11)."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from PIL import Image

try:
    import imagehash
except ImportError:
    imagehash = None

SplitName = Literal["train", "validation", "test"]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "freshness44"
IMAGE_ROOT = DATA_ROOT / "Freshness44"
LABEL_MAPPING_PATH = PROJECT_ROOT / "reports" / "dataset_preparation" / "label_mapping.json"
EXCLUDED_CSV = PROJECT_ROOT / "reports" / "dataset_preparation" / "excluded_samples.csv"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "splits" / "freshness44"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif", ".tif", ".tiff"}
FRESHNESS_SET = frozenset({"Fresh", "Rotten"})
SPLIT_NAMES: tuple[SplitName, ...] = ("train", "validation", "test")
TARGET_RATIOS: dict[SplitName, float] = {"train": 0.70, "validation": 0.15, "test": 0.15}
SEED = 42
COST_WEIGHTS = {"total": 1.0, "produce": 2.0, "freshness": 1.0, "joint": 2.0}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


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


def load_label_mapping(path: Path = LABEL_MAPPING_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_excluded_paths(path: Path = EXCLUDED_CSV) -> set[str]:
    excluded: set[str] = set()
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            excluded.add(row["image_path"])
    return excluded


def load_excluded_records(path: Path = EXCLUDED_CSV) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@dataclass
class ImageRecord:
    image_path: str
    sha256: str
    group_id: str
    original_folder: str
    produce_label: str
    produce_index: int
    freshness_label: str
    freshness_index: int
    split: SplitName | None = None
    sample_status: str = "eligible"


@dataclass
class GroupRecord:
    group_id: str
    size: int
    produce_label: str
    freshness_label: str
    paths: list[str]


@dataclass
class SplitState:
    totals: dict[SplitName, int] = field(
        default_factory=lambda: {name: 0 for name in SPLIT_NAMES}
    )
    produce: dict[SplitName, Counter[str]] = field(
        default_factory=lambda: {name: Counter() for name in SPLIT_NAMES}
    )
    freshness: dict[SplitName, Counter[str]] = field(
        default_factory=lambda: {name: Counter() for name in SPLIT_NAMES}
    )
    joint: dict[SplitName, Counter[tuple[str, str]]] = field(
        default_factory=lambda: {name: Counter() for name in SPLIT_NAMES}
    )


def build_folder_label_maps(mapping: dict) -> tuple[dict[str, tuple[str, int, str, int]], list[str]]:
    produce_classes: list[str] = mapping["produce_classes"]
    produce_to_idx = {name: i for i, name in enumerate(produce_classes)}
    freshness_classes: list[str] = mapping["freshness_classes"]
    fresh_to_idx = {name: i for i, name in enumerate(freshness_classes)}
    folder_map: dict[str, tuple[str, int, str, int]] = {}
    for row in mapping["folder_mappings"]:
        folder = row["original_folder"]
        prod = row["canonical_produce"]
        fresh = row["freshness"]
        folder_map[folder] = (prod, produce_to_idx[prod], fresh, fresh_to_idx[fresh])
    return folder_map, produce_classes


def pre_split_validate(
    mapping: dict,
    excluded: set[str],
    verify_readable: bool = True,
) -> tuple[list[Path], list[str]]:
    """Return all image paths under Freshness44 and validation errors (empty if OK)."""
    errors: list[str] = []
    folder_map, produce_classes = build_folder_label_maps(mapping)

    if len(produce_classes) != 21:
        errors.append(f"Expected 21 produce classes, got {len(produce_classes)}")
    if mapping["freshness_classes"] != ["Fresh", "Rotten"]:
        errors.append("Freshness classes must be Fresh and Rotten")

    if len(excluded) != 4:
        errors.append(f"Expected 4 excluded paths, got {len(excluded)}")

    records = load_excluded_records()
    for row in records:
        rel = row["image_path"]
        full = DATA_ROOT / rel
        if not full.is_file():
            errors.append(f"Excluded path missing: {rel}")
            continue
        digest = sha256_file(full)
        if digest != row["sha256"]:
            errors.append(f"Excluded SHA mismatch for {rel}")

    images: list[Path] = []
    unexpected: list[str] = []
    for path in sorted(IMAGE_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(DATA_ROOT).as_posix()
        suf = path.suffix.lower()
        if suf not in IMAGE_EXTS:
            unexpected.append(rel)
            continue
        parts = rel.split("/")
        if len(parts) < 2:
            errors.append(f"Unexpected path layout: {rel}")
            continue
        folder = parts[1]
        if folder not in folder_map:
            errors.append(f"Unknown class folder: {folder}")
        images.append(path)

    if unexpected:
        errors.append(f"Unexpected non-image files: {unexpected[:20]}")

    eligible_paths = [p for p in images if p.relative_to(DATA_ROOT).as_posix() not in excluded]
    if len(eligible_paths) + len(excluded) != len(images):
        errors.append("Excluded set does not partition dataset images")
    if len(eligible_paths) != mapping["total_images_eligible"]:
        errors.append(
            f"Eligible count {len(eligible_paths)} != "
            f"{mapping['total_images_eligible']} from label mapping"
        )

    grape_folders = [f for f in folder_map if f.startswith("Grapes_") or f.startswith("Grape_")]
    if len(grape_folders) != 4:
        errors.append(f"Expected 4 Grape/Grapes folders, got {len(grape_folders)}")

    if verify_readable and not errors:
        for path in eligible_paths:
            try:
                with Image.open(path) as im:
                    im.verify()
                with Image.open(path) as im:
                    im.load()
            except Exception as exc:
                errors.append(f"Unreadable: {path.relative_to(DATA_ROOT)}: {exc}")
                if len(errors) > 50:
                    break

    return images, errors


def discover_records(
    mapping: dict,
    excluded: set[str],
    images: list[Path] | None = None,
) -> list[ImageRecord]:
    folder_map, _ = build_folder_label_maps(mapping)
    if images is None:
        images = [p for p in IMAGE_ROOT.rglob("*") if p.suffix.lower() in IMAGE_EXTS]

    sha_to_paths: dict[str, list[tuple[str, ImageRecord]]] = defaultdict(list)
    records: list[ImageRecord] = []

    for path in sorted(images):
        rel = path.relative_to(DATA_ROOT).as_posix()
        project_rel = (Path("data") / "raw" / "freshness44" / rel).as_posix()
        if rel in excluded:
            continue
        folder = rel.split("/")[1]
        if folder not in folder_map:
            raise ValueError(f"Unknown folder for {rel}")
        prod, prod_i, fresh, fresh_i = folder_map[folder]
        digest = sha256_file(path)
        rec = ImageRecord(
            image_path=project_rel,
            sha256=digest,
            group_id=digest,
            original_folder=folder,
            produce_label=prod,
            produce_index=prod_i,
            freshness_label=fresh,
            freshness_index=fresh_i,
        )
        records.append(rec)
        sha_to_paths[digest].append((rel, rec))

    for digest, items in sha_to_paths.items():
        if len(items) > 1:
            labels = {(r.produce_label, r.freshness_label) for _, r in items}
            paths = [p for p, _ in items]
            raise ValueError(
                "New exact duplicate SHA-256 group discovered; stop before split. "
                f"hash={digest} paths={paths} labels={labels}"
            )

    if len(records) != mapping["total_images_eligible"]:
        raise ValueError(f"Record count {len(records)} != eligible {mapping['total_images_eligible']}")

    return records


def build_groups(records: list[ImageRecord]) -> list[GroupRecord]:
    by_id: dict[str, GroupRecord] = {}
    for rec in records:
        if rec.group_id not in by_id:
            by_id[rec.group_id] = GroupRecord(
                group_id=rec.group_id,
                size=0,
                produce_label=rec.produce_label,
                freshness_label=rec.freshness_label,
                paths=[],
            )
        group = by_id[rec.group_id]
        group.size += 1
        group.paths.append(rec.image_path)
        joint = (rec.produce_label, rec.freshness_label)
        if (group.produce_label, group.freshness_label) != joint:
            raise ValueError(f"Group {rec.group_id} has conflicting labels")
    groups = list(by_id.values())
    groups.sort(key=lambda g: (-g.size, g.group_id))
    rng = random.Random(SEED)
    rng.shuffle(groups)
    groups.sort(key=lambda g: (-g.size, g.group_id))
    return groups


def _l1_produce(state: SplitState, targets: dict[SplitName, Counter[str]], n_total: int) -> float:
    err = 0.0
    for split in SPLIT_NAMES:
        for _class, target in targets[split].items():
            err += abs(state.produce[split][_class] - target)
    return err / max(n_total, 1)


def _l1_fresh(state: SplitState, targets: dict[SplitName, Counter[str]], n_total: int) -> float:
    err = 0.0
    for split in SPLIT_NAMES:
        for _class, target in targets[split].items():
            err += abs(state.freshness[split][_class] - target)
    return err / max(n_total, 1)


def _l1_joint(
    state: SplitState,
    targets: dict[SplitName, Counter[tuple[str, str]]],
    n_total: int,
) -> float:
    err = 0.0
    for split in SPLIT_NAMES:
        for key, target in targets[split].items():
            err += abs(state.joint[split][key] - target)
    return err / max(n_total, 1)


def _total_ratio_cost(state: SplitState, n_total: int) -> float:
    err = 0.0
    for split in SPLIT_NAMES:
        err += abs(state.totals[split] / n_total - TARGET_RATIOS[split])
    return err


def _apply_group(state: SplitState, split: SplitName, group: GroupRecord) -> None:
    state.totals[split] += group.size
    state.produce[split][group.produce_label] += group.size
    state.freshness[split][group.freshness_label] += group.size
    state.joint[split][(group.produce_label, group.freshness_label)] += group.size


def _assignment_cost(
    state: SplitState,
    split: SplitName,
    group: GroupRecord,
    n_total: int,
    prod_targets: dict[SplitName, Counter[str]],
    fresh_targets: dict[SplitName, Counter[str]],
    joint_targets: dict[SplitName, Counter[tuple[str, str]]],
) -> float:
    trial = SplitState(
        totals=dict(state.totals),
        produce={s: Counter(state.produce[s]) for s in SPLIT_NAMES},
        freshness={s: Counter(state.freshness[s]) for s in SPLIT_NAMES},
        joint={s: Counter(state.joint[s]) for s in SPLIT_NAMES},
    )
    _apply_group(trial, split, group)
    return (
        COST_WEIGHTS["total"] * _total_ratio_cost(trial, n_total)
        + COST_WEIGHTS["produce"] * _l1_produce(trial, prod_targets, n_total)
        + COST_WEIGHTS["freshness"] * _l1_fresh(trial, fresh_targets, n_total)
        + COST_WEIGHTS["joint"] * _l1_joint(trial, joint_targets, n_total)
    )


def assign_groups(groups: list[GroupRecord], n_total: int) -> dict[str, SplitName]:
    prod_targets, fresh_targets, joint_targets = _build_targets_from_groups(groups, n_total)
    state = SplitState()
    assignment: dict[str, SplitName] = {}
    for group in groups:
        best_split: SplitName | None = None
        best_cost = math.inf
        for split in SPLIT_NAMES:
            cost = _assignment_cost(
                state,
                split,
                group,
                n_total,
                prod_targets,
                fresh_targets,
                joint_targets,
            )
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_split = split
            elif math.isclose(cost, best_cost, rel_tol=0, abs_tol=1e-12) and best_split is not None:
                if SPLIT_NAMES.index(split) < SPLIT_NAMES.index(best_split):
                    best_split = split
        if best_split is None:
            best_split = "train"
        _apply_group(state, best_split, group)
        assignment[group.group_id] = best_split
        for path in group.paths:
            assignment[path] = best_split
    return assignment


def _build_targets_from_groups(
    groups: list[GroupRecord],
    n_total: int,
) -> tuple[
    dict[SplitName, Counter[str]],
    dict[SplitName, Counter[str]],
    dict[SplitName, Counter[tuple[str, str]]],
]:
    global_prod = Counter()
    global_fresh = Counter()
    global_joint: Counter[tuple[str, str]] = Counter()
    for g in groups:
        global_prod[g.produce_label] += g.size
        global_fresh[g.freshness_label] += g.size
        global_joint[(g.produce_label, g.freshness_label)] += g.size
    prod_targets: dict[SplitName, Counter[str]] = {}
    fresh_targets: dict[SplitName, Counter[str]] = {}
    joint_targets: dict[SplitName, Counter[tuple[str, str]]] = {}
    for split in SPLIT_NAMES:
        ratio = TARGET_RATIOS[split]
        prod_targets[split] = Counter({c: ratio * n for c, n in global_prod.items()})
        fresh_targets[split] = Counter({c: ratio * n for c, n in global_fresh.items()})
        joint_targets[split] = Counter({k: ratio * n for k, n in global_joint.items()})
    return prod_targets, fresh_targets, joint_targets


def run_assignment(records: list[ImageRecord]) -> dict[str, SplitName]:
    groups = build_groups(records)
    n_total = sum(g.size for g in groups)
    path_assignment = assign_groups(groups, n_total)
    for rec in records:
        rec.split = path_assignment[rec.image_path]
    return path_assignment


def write_csv(path: Path, records: list[ImageRecord], split: SplitName) -> None:
    rows = [r for r in records if r.split == split]
    fieldnames = [
        "image_path",
        "sha256",
        "group_id",
        "original_folder",
        "produce_label",
        "produce_index",
        "freshness_label",
        "freshness_index",
        "split",
        "sample_status",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in sorted(rows, key=lambda r: r.image_path):
            writer.writerow(
                {
                    "image_path": rec.image_path,
                    "sha256": rec.sha256,
                    "group_id": rec.group_id,
                    "original_folder": rec.original_folder,
                    "produce_label": rec.produce_label,
                    "produce_index": rec.produce_index,
                    "freshness_label": rec.freshness_label,
                    "freshness_index": rec.freshness_index,
                    "split": rec.split,
                    "sample_status": rec.sample_status,
                }
            )


def write_artifacts(
    records: list[ImageRecord],
    mapping: dict,
    output_dir: Path,
    *,
    created_at: str | None = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if created_at is None:
        created_at = datetime.now(timezone.utc).isoformat()

    write_csv(output_dir / "train.csv", records, "train")
    write_csv(output_dir / "validation.csv", records, "validation")
    write_csv(output_dir / "test.csv", records, "test")

    summary = summarize_split(records)
    summary["created_at_utc"] = created_at

    manifest = {
        "dataset_id": "siavash93/freshness44",
        "dataset_image_root": "data/raw/freshness44/Freshness44",
        "eligible_image_count": mapping["total_images_eligible"],
        "excluded_image_count": mapping["total_images_excluded"],
        "produce_classes": mapping["produce_classes"],
        "freshness_classes": mapping["freshness_classes"],
        "split_proportions": TARGET_RATIOS,
        "random_seed": SEED,
        "grouping_policy": "SHA-256 group_id equals file hash; basename not used; pHash buckets not auto-merged",
        "assignment_algorithm": (
            "Greedy stratified group assignment: sort groups by (-size, group_id), "
            "shuffle with seed 42 then stable re-sort; assign each group to split minimizing "
            "weighted L1 deviation from marginal and joint label targets plus split size ratios "
            f"(weights {COST_WEIGHTS}); ties prefer train < validation < test"
        ),
        "references": {
            "label_mapping": "reports/dataset_preparation/label_mapping.json",
            "excluded_samples": "reports/dataset_preparation/excluded_samples.csv",
            "audit": "reports/dataset_audit/freshness44_audit.json",
        },
        "created_at_utc": created_at,
        "counts": summary["split_counts"],
    }

    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output_dir / "split_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def summarize_split(records: list[ImageRecord]) -> dict:
    split_counts = Counter(r.split for r in records)
    n = len(records)
    produce_per_split = {s: Counter() for s in SPLIT_NAMES}
    fresh_per_split = {s: Counter() for s in SPLIT_NAMES}
    joint_per_split = {s: Counter() for s in SPLIT_NAMES}
    for r in records:
        assert r.split is not None
        produce_per_split[r.split][r.produce_label] += 1
        fresh_per_split[r.split][r.freshness_label] += 1
        joint_per_split[r.split][(r.produce_label, r.freshness_label)] += 1

    targets = {name: TARGET_RATIOS[name] * n for name in SPLIT_NAMES}
    deviations = {name: split_counts[name] - targets[name] for name in SPLIT_NAMES}

    return {
        "total_rows": n,
        "split_counts": dict(split_counts),
        "split_percentages": {k: split_counts[k] / n for k in SPLIT_NAMES},
        "target_counts": targets,
        "count_deviation_from_target": deviations,
        "produce_per_split": {
            s: dict(produce_per_split[s]) for s in SPLIT_NAMES
        },
        "freshness_per_split": {s: dict(fresh_per_split[s]) for s in SPLIT_NAMES},
        "joint_per_split": {
            s: {f"{a}|{b}": c for (a, b), c in joint_per_split[s].items()}
            for s in SPLIT_NAMES
        },
    }


def validate_manifests(
    records: list[ImageRecord],
    excluded: set[str],
    mapping: dict,
    *,
    run_phash_validation: bool = True,
) -> dict:
    """Return validation report dict; raises ValueError on hard failures."""
    issues: list[str] = []
    n = len(records)
    if n != 53612:
        issues.append(f"Expected 53612 rows, got {n}")

    paths = [r.image_path for r in records]
    if len(paths) != len(set(paths)):
        issues.append("Duplicate image_path in records")

    excluded_project = {
        (Path("data") / "raw" / "freshness44" / p).as_posix() for p in excluded
    }
    for r in records:
        if r.image_path in excluded_project:
            issues.append(f"Excluded path in split: {r.image_path}")

    sha_splits: dict[str, set[SplitName]] = defaultdict(set)
    for r in records:
        sha_splits[r.sha256].add(r.split)  # type: ignore[arg-type]
    cross_sha = [h for h, splits in sha_splits.items() if len(splits) > 1]
    if cross_sha:
        issues.append(f"SHA-256 crosses splits: {len(cross_sha)} groups")

    produce_global = Counter(r.produce_label for r in records)
    fresh_global = Counter(r.freshness_label for r in records)
    if len(produce_global) != 21:
        issues.append(f"Produce classes in manifest: {len(produce_global)}")
    if set(fresh_global) != {"Fresh", "Rotten"}:
        issues.append("Missing freshness class")

    if issues:
        raise ValueError("Split validation failed:\n" + "\n".join(issues))

    joint_global = Counter((r.produce_label, r.freshness_label) for r in records)
    low_joint = [(k, v) for k, v in sorted(joint_global.items()) if v < 10]

    if run_phash_validation:
        phash_report = compute_phash_cross_split_report(records)
    else:
        phash_report = {"skipped": True}

    return {
        "status": "PASS",
        "total_rows": n,
        "split_counts": dict(Counter(r.split for r in records)),
        "produce_classes_present": len(produce_global),
        "joint_cells": len(joint_global),
        "low_joint_cells": [{"produce": k[0], "freshness": k[1], "count": v} for k, v in low_joint],
        "sha256_cross_split_groups": 0,
        "phash": phash_report,
    }


def compute_phash_cross_split_report(records: list[ImageRecord]) -> dict:
    if imagehash is None:
        return {"available": False, "note": "imagehash not installed"}
    by_phash: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        full = PROJECT_ROOT / rec.image_path
        try:
            with Image.open(full) as im:
                ph = str(imagehash.phash(im))
        except Exception:
            continue
        by_phash[ph].append(rec)

    cross_split_buckets = []
    for ph, items in by_phash.items():
        splits = {r.split for r in items}
        if len(splits) > 1:
            cross_split_buckets.append(
                {
                    "phash": ph,
                    "count": len(items),
                    "splits": sorted(splits),
                    "sample_paths": [r.image_path for r in items[:5]],
                }
            )
    cross_split_buckets.sort(key=lambda x: x["count"], reverse=True)

    # Hamming distance <= 5 across splits (sampled — full O(n^2) too heavy)
    cross_near: list[dict] = []
    sample_records = records[:: max(1, len(records) // 2000)][:2000]
    hashes = []
    for rec in sample_records:
        full = PROJECT_ROOT / rec.image_path
        try:
            with Image.open(full) as im:
                hashes.append((imagehash.phash(im), rec))
        except Exception:
            continue
    for i, (h1, r1) in enumerate(hashes):
        for h2, r2 in hashes[i + 1 : i + 51]:
            dist = h1 - h2
            if dist <= 5 and r1.split != r2.split:
                cross_near.append(
                    {
                        "distance": int(dist),
                        "path_a": r1.image_path,
                        "split_a": r1.split,
                        "path_b": r2.image_path,
                        "split_b": r2.split,
                    }
                )
    cross_near = cross_near[:50]

    return {
        "available": True,
        "identical_phash_cross_split_bucket_count": len(cross_split_buckets),
        "top_identical_phash_cross_split_buckets": cross_split_buckets[:15],
        "sample_hamming_le5_cross_split_pairs": cross_near,
        "note": "Near-duplicate leakage may remain; pHash buckets were not used as hard groups",
    }


def create_splits(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    verify_readable: bool = True,
    run_phash_validation: bool = True,
) -> dict:
    mapping = load_label_mapping()
    excluded = load_excluded_paths()
    _images, errors = pre_split_validate(mapping, excluded, verify_readable=verify_readable)
    if errors:
        raise ValueError("Pre-split validation failed:\n" + "\n".join(errors))

    records = discover_records(mapping, excluded)
    run_assignment(records)

    records_b = [replace(r, split=None) for r in records]
    run_assignment(records_b)
    assign_a = {r.image_path: r.split for r in records}
    assign_b = {r.image_path: r.split for r in records_b}
    if assign_a != assign_b:
        raise ValueError("Reproducibility check failed: assignments differ between runs")

    write_artifacts(records, mapping, output_dir)
    validation = validate_manifests(records, excluded, mapping)
    validation["reproducibility"] = "PASS (duplicate in-memory assignment)"
    if not run_phash_validation:
        validation["phash"] = {"skipped": True}
    return validation