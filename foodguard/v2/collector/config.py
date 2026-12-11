"""V2 collector settings. These values do not change V1 image or training settings."""

from pathlib import Path

METADATA_VERSION = "1"
SCHEMA_NAME = "foodguard-v2-sample"
TARGET_PER_CLASS = 1000
MIN_WIDTH = 224
MIN_HEIGHT = 224
SUPPORTED_FORMATS = frozenset({"JPEG", "PNG"})
SUPPORTED_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
DEFAULT_MAX_PIXELS = 40_000_000
DEFAULT_PHASH_THRESHOLD = 10
DEFAULT_MAX_RETRIES = 2
DEFAULT_BACKOFF_SECONDS = 0.5
OOD_GROUPS = frozenset({"unseen_produce", "non_produce", "quality_reject"})
FRESHNESS_LABELS = frozenset({"fresh", "rotten"})
JOB_STATUSES = frozenset({"pending", "running", "paused", "completed", "failed"})
VERIFICATION_STATUSES = frozenset({"verified", "manual_review", "blocked"})
UNKNOWN_LICENSE_IDS = frozenset({"", "unknown", "not documented", "not_documented"})

PROTECTED_RELATIVE_PATHS = (
    Path("data/raw"),
    Path("data/splits"),
    Path("data/v1"),
    Path("outputs"),
    Path("app"),
    Path("reports/dataset_preparation"),
)

V2_DATA_RELATIVE = Path("data/v2")
V2_SUBDIRECTORIES = (
    "temporary",
    "raw",
    "validated",
    "manifests",
    "metadata",
    "jobs",
    "logs",
)
