"""Canonical Freshness44 produce and freshness vocabularies (Gate 3)."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LABEL_MAPPING = PROJECT_ROOT / "reports" / "dataset_preparation" / "label_mapping.json"
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "freshness44"

NUM_PRODUCE = 21
NUM_FRESHNESS = 2


@lru_cache(maxsize=4)
def load_label_mapping(path: str | None = None) -> dict:
    mapping_path = Path(path) if path else DEFAULT_LABEL_MAPPING
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    _validate_mapping(payload)
    return payload


def _validate_mapping(payload: dict) -> None:
    if payload.get("produce_class_count") != NUM_PRODUCE:
        raise ValueError("Label mapping produce_class_count must be 21.")
    if len(payload.get("produce_classes", [])) != NUM_PRODUCE:
        raise ValueError("Label mapping must list 21 produce classes.")
    if payload.get("freshness_classes") != ["Fresh", "Rotten"]:
        raise ValueError("Freshness classes must be Fresh and Rotten.")


def produce_class_names(mapping: dict | None = None) -> tuple[str, ...]:
    data = mapping or load_label_mapping()
    return tuple(data["produce_classes"])


def freshness_class_names(mapping: dict | None = None) -> tuple[str, ...]:
    data = mapping or load_label_mapping()
    return tuple(data["freshness_classes"])


def produce_class_names_lower(mapping: dict | None = None) -> tuple[str, ...]:
    return tuple(name.lower() for name in produce_class_names(mapping))


def freshness_class_names_lower(mapping: dict | None = None) -> tuple[str, ...]:
    return tuple(name.lower() for name in freshness_class_names(mapping))