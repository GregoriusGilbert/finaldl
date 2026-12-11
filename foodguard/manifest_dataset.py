"""PyTorch datasets backed by Freshness44 CSV split manifests."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from foodguard.preprocessing import build_preprocess_transforms, load_rgb_path
from foodguard.produce_labels import (
    DEFAULT_SPLIT_DIR,
    freshness_class_names,
    load_label_mapping,
    produce_class_names,
)

REQUIRED_COLUMNS = frozenset(
    {
        "image_path",
        "produce_label",
        "produce_index",
        "freshness_label",
        "freshness_index",
        "split",
        "sample_status",
    }
)


@dataclass(frozen=True)
class ManifestRow:
    image_path: str
    sha256: str
    group_id: str
    original_folder: str
    produce_label: str
    produce_index: int
    freshness_label: str
    freshness_index: int
    split: str
    sample_status: str


def load_manifest_csv(path: Path, expected_split: str | None = None) -> list[ManifestRow]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest not found: {path}")
    rows: list[ManifestRow] = []
    with path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
            raise ValueError(f"Manifest {path} missing columns: {sorted(missing)}")
        for line_no, raw in enumerate(reader, start=2):
            row = ManifestRow(
                image_path=raw["image_path"],
                sha256=raw.get("sha256", ""),
                group_id=raw.get("group_id", ""),
                original_folder=raw["original_folder"],
                produce_label=raw["produce_label"],
                produce_index=int(raw["produce_index"]),
                freshness_index=int(raw["freshness_index"]),
                freshness_label=raw["freshness_label"],
                split=raw["split"],
                sample_status=raw["sample_status"],
            )
            if row.sample_status != "eligible":
                raise ValueError(f"{path}:{line_no} sample_status must be eligible, got {row.sample_status!r}")
            if expected_split is not None and row.split != expected_split:
                raise ValueError(f"{path}:{line_no} split column must be {expected_split!r}")
            rows.append(row)
    if not rows:
        raise ValueError(f"Manifest {path} is empty.")
    return rows


def validate_manifest_against_label_mapping(rows: list[ManifestRow], mapping: dict) -> None:
    produce = produce_class_names(mapping)
    fresh = freshness_class_names(mapping)
    if list(produce) != list(mapping["produce_classes"]):
        raise ValueError("Produce class order mismatch.")
    for row in rows:
        if row.produce_label not in produce:
            raise ValueError(f"Unknown produce label {row.produce_label!r} in {row.image_path}")
        if row.freshness_label not in fresh:
            raise ValueError(f"Unknown freshness {row.freshness_label!r} in {row.image_path}")
        if row.produce_index != produce.index(row.produce_label):
            raise ValueError(f"produce_index mismatch for {row.image_path}")
        if row.freshness_index != fresh.index(row.freshness_label):
            raise ValueError(f"freshness_index mismatch for {row.image_path}")


def verify_manifest_paths(rows: list[ManifestRow], project_root: Path) -> None:
    missing = [r.image_path for r in rows if not (project_root / r.image_path).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest paths missing; first: {missing[0]}")


class Freshness44ManifestDataset(Dataset[dict[str, object]]):
    def __init__(
        self,
        rows: list[ManifestRow],
        transform: transforms.Compose,
        project_root: Path,
    ) -> None:
        self.rows = rows
        self.transform = transform
        self.project_root = Path(project_root)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.rows[index]
        path = self.project_root / row.image_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing image: {path}")
        rgb = load_rgb_path(path)
        image: Tensor = self.transform(rgb)
        return {
            "image": image,
            "produce_label": torch.tensor(row.produce_index, dtype=torch.long),
            "freshness_label": torch.tensor(row.freshness_index, dtype=torch.long),
            "image_path": row.image_path,
        }


def _collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    return {
        "image": torch.stack([item["image"] for item in batch], dim=0),  # type: ignore[arg-type]
        "produce_label": torch.stack([item["produce_label"] for item in batch], dim=0),  # type: ignore[arg-type]
        "freshness_label": torch.stack([item["freshness_label"] for item in batch], dim=0),  # type: ignore[arg-type]
        "image_path": [item["image_path"] for item in batch],
    }


def build_manifest_dataloader(
    rows: list[ManifestRow],
    *,
    project_root: Path,
    transform: transforms.Compose,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    persistent_workers: bool = False,
    seed: int = 42,
) -> DataLoader:
    import random

    dataset = Freshness44ManifestDataset(rows, transform, project_root)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    generator = torch.Generator()
    generator.manual_seed(seed)

    def seed_worker(worker_id: int) -> None:
        worker_seed = (torch.initial_seed() + worker_id) % 2**32
        random.seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers and num_workers > 0,
        collate_fn=_collate_batch,
        generator=generator,
        worker_init_fn=seed_worker if num_workers > 0 else None,
    )


def load_split_manifests(
    manifest_dir: Path | None = None,
    project_root: Path | None = None,
    *,
    verify_paths: bool = True,
) -> dict[str, list[ManifestRow]]:
    root = project_root or Path(__file__).resolve().parents[1]
    split_dir = manifest_dir or DEFAULT_SPLIT_DIR
    mapping = load_label_mapping()
    splits = {
        "train": load_manifest_csv(split_dir / "train.csv", expected_split="train"),
        "validation": load_manifest_csv(split_dir / "validation.csv", expected_split="validation"),
        "test": load_manifest_csv(split_dir / "test.csv", expected_split="test"),
    }
    for name, rows in splits.items():
        validate_manifest_against_label_mapping(rows, mapping)
        if verify_paths:
            verify_manifest_paths(rows, root)
    return splits


def training_label_counts(train_rows: list[ManifestRow]) -> tuple[Counter[int], Counter[int]]:
    produce = Counter(row.produce_index for row in train_rows)
    freshness = Counter(row.freshness_index for row in train_rows)
    return produce, freshness