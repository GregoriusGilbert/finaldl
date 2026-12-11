"""Load the proposed experiment settings shared by the three backbones.

Class names stay unset until a dataset audit report exists on disk. These files
do not measure Freshness44 and do not start training.
"""

import json
from pathlib import Path

from foodguard.config import parse_model_name

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
DEFAULT_AUDIT_REPORT = (
    Path(__file__).resolve().parent.parent / "reports" / "dataset_audit" / "freshness44_audit.md"
)

_REQUIRED = (
    "model_name",
    "image_size",
    "batch_size",
    "optimizer",
    "weight_decay",
    "loss",
    "fruit_loss_weight",
    "freshness_loss_weight",
    "learning_rate",
    "epochs",
    "proposed_scheduler",
    "early_stopping_patience",
    "seed",
    "dropout",
    "pretrained",
    "label_map",
    "multi_task",
)


def load_experiment(
    model_name: str,
    config_dir: Path = DEFAULT_CONFIG_DIR,
    audit_report: Path | None = None,
) -> dict[str, object]:
    """Merge configs/shared.json with the backbone file and reject unverified labels."""
    selected = parse_model_name(model_name)
    root = Path(config_dir)
    shared = _read_json(root / "shared.json")
    specific = _read_json(root / f"{selected}.json")
    if specific.get("model_name") != selected:
        raise ValueError(f"{selected}.json does not set model_name to {selected}.")
    merged = {**shared, **specific}
    missing = [key for key in _REQUIRED if key not in merged]
    if missing:
        raise ValueError(f"Experiment config is missing: {', '.join(missing)}.")
    _validate_training_fields(merged)
    resolved_audit = audit_report
    if resolved_audit is None and root.resolve() == DEFAULT_CONFIG_DIR.resolve() and DEFAULT_AUDIT_REPORT.is_file():
        resolved_audit = DEFAULT_AUDIT_REPORT
    validate_proposal(merged, audit_report=resolved_audit)
    return merged


def validate_proposal(payload: dict[str, object], audit_report: Path | None = None) -> None:
    """Reject a fixed label map or an enabled second head until an audit file exists."""
    label_map = payload.get("label_map", None)
    multi_task = payload.get("multi_task")
    if multi_task not in {"conditional", "enabled", "disabled"}:
        raise ValueError("multi_task must be conditional, enabled, or disabled.")
    if label_map is not None and not _is_label_list(label_map):
        raise ValueError("label_map must be a list of class names.")
    report_ok = audit_report is not None and Path(audit_report).is_file()
    if (label_map is not None or multi_task == "enabled") and not report_ok:
        raise ValueError(
            "A label map or an enabled multi-task setup requires an existing dataset audit report."
        )
    mapping_path = payload.get("label_mapping_path")
    has_mapping_file = isinstance(mapping_path, str) and Path(mapping_path).is_file()
    if multi_task == "enabled" and not label_map and not has_mapping_file:
        raise ValueError("multi_task cannot be enabled without a label map or label_mapping_path.")


def partition_settings(
    specs: list[dict[str, object]],
) -> tuple[dict[str, object], dict[str, list[object]]]:
    """Split fields that match across specs from fields that differ."""
    if len(specs) < 2:
        raise ValueError("At least two experiment specs are required.")
    keys = set(specs[0])
    for spec in specs[1:]:
        if set(spec) != keys:
            raise ValueError("Experiment specs do not have the same fields.")
    identical: dict[str, object] = {}
    varying: dict[str, list[object]] = {}
    for key in sorted(keys):
        values = [spec[key] for spec in specs]
        if all(value == values[0] for value in values):
            identical[key] = values[0]
        else:
            varying[key] = values
    return identical, varying


def _validate_training_fields(payload: dict[str, object]) -> None:
    parse_model_name(str(payload["model_name"]))
    _positive_int(payload["image_size"], "image_size")
    _positive_int(payload["batch_size"], "batch_size")
    _positive_int(payload["epochs"], "epochs")
    patience = payload["early_stopping_patience"]
    if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
        raise ValueError("early_stopping_patience must be a non-negative integer.")
    seed = payload["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    _non_negative_float(payload["weight_decay"], "weight_decay")
    _positive_float(payload["learning_rate"], "learning_rate")
    _positive_float(payload["fruit_loss_weight"], "fruit_loss_weight")
    _positive_float(payload["freshness_loss_weight"], "freshness_loss_weight")
    dropout = payload["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= float(dropout) < 1:
        raise ValueError("dropout must be in the half-open interval [0, 1).")
    if payload["optimizer"] != "adam":
        raise ValueError("The initial proposal uses Adam.")
    if payload["loss"] != "cross_entropy":
        raise ValueError("The initial proposal uses cross-entropy.")
    if payload["proposed_scheduler"] not in {"cosine_annealing", "none"}:
        raise ValueError("proposed_scheduler must be cosine_annealing or none.")
    if not isinstance(payload["pretrained"], bool):
        raise ValueError("pretrained must be a boolean.")


def _is_label_list(value: object) -> bool:
    return isinstance(value, list) and len(value) > 0 and all(isinstance(item, str) and item.strip() for item in value)


def _positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")


def _positive_float(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) <= 0:
        raise ValueError(f"{name} must be positive.")


def _non_negative_float(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or float(value) < 0:
        raise ValueError(f"{name} must be non-negative.")


def _read_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config '{path}' was not found.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Experiment config '{path}' must be a JSON object.")
    return payload
