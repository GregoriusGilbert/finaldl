#!/usr/bin/env python3
"""Phase 14A: one-shot test evaluation for all Phase 13 best checkpoints (no training)."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from foodguard.checkpoints import load_model_from_checkpoint
from foodguard.device import get_device
from foodguard.manifest_dataset import (
    build_manifest_dataloader,
    load_manifest_csv,
    validate_manifest_against_label_mapping,
    verify_manifest_paths,
)
from foodguard.metrics import aggregate_latency_ms, classification_scores, mean_f1, save_confusion_matrix
from foodguard.models import count_parameters
from foodguard.preprocessing import build_preprocess_transforms
from foodguard.produce_labels import (
    freshness_class_names_lower,
    load_label_mapping,
    produce_class_names_lower,
)

LABEL_MAPPING = PROJECT_ROOT / "reports/dataset_preparation/label_mapping.json"
MANIFEST_DIR = PROJECT_ROOT / "data/splits/freshness44"
TEST_CSV = MANIFEST_DIR / "test.csv"
MODELS = [
    ("custom_cnn", PROJECT_ROOT / "outputs/experiments/custom_cnn/best.pt"),
    ("resnet18", PROJECT_ROOT / "outputs/experiments/resnet18/best.pt"),
    ("efficientnet_b0", PROJECT_ROOT / "outputs/experiments/efficientnet_b0/best.pt"),
]
REPORT_DIR = PROJECT_ROOT / "reports/experiments"
FIG_DIR = REPORT_DIR / "figures" / "phase14a"
CM_DIR = REPORT_DIR / "phase14a_confusion_matrices"
PRED_DIR = REPORT_DIR / "phase14a_predictions"
RESULTS_JSON = REPORT_DIR / "phase14a_results.json"
BATCH_SIZE = 32
NUM_WORKERS = 4


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_pre_validation() -> dict:
    mapping = load_label_mapping(str(LABEL_MAPPING))
    splits = {}
    for name in ("train", "validation", "test"):
        path = MANIFEST_DIR / f"{name}.csv"
        rows = load_manifest_csv(path, expected_split=name)
        validate_manifest_against_label_mapping(rows, mapping)
        verify_manifest_paths(rows, PROJECT_ROOT)
        splits[name] = rows

    train_paths = {r.image_path for r in splits["train"]}
    val_paths = {r.image_path for r in splits["validation"]}
    test_paths = {r.image_path for r in splits["test"]}

    group_splits: dict[str, set[str]] = defaultdict(set)
    all_rows = splits["train"] + splits["validation"] + splits["test"]
    for row in all_rows:
        group_splits[row.group_id].add(row.split)
    cross_sha = [gid for gid, ss in group_splits.items() if len(ss) > 1]

    test_rows = splits["test"]
    produce_indices = {r.produce_index for r in test_rows}
    fresh_indices = {r.freshness_index for r in test_rows}

    ck_checks = []
    for model_name, ck_path in MODELS:
        if not ck_path.is_file():
            ck_checks.append({"model": model_name, "ok": False, "error": "missing checkpoint"})
            continue
        payload = torch.load(ck_path, map_location="cpu", weights_only=False)
        ck_checks.append(
            {
                "model": model_name,
                "ok": True,
                "format": payload.get("format"),
                "epoch": payload.get("epoch"),
                "best_val_mean_f1": payload.get("best_val_mean_f1"),
                "model_name_in_ckpt": payload.get("model_name"),
                "has_optimizer": "optimizer_state_dict" in payload,
            }
        )

    critical_failures = []
    if train_paths & val_paths:
        critical_failures.append("path overlap train∩val")
    if train_paths & test_paths:
        critical_failures.append("path overlap train∩test")
    if val_paths & test_paths:
        critical_failures.append("path overlap val∩test")
    if cross_sha:
        critical_failures.append(f"SHA group_id crosses splits: {len(cross_sha)}")
    if len(test_rows) != 8040:
        critical_failures.append(f"test row count {len(test_rows)} != 8040")
    if produce_indices != set(range(21)):
        critical_failures.append(f"test produce index coverage: {sorted(produce_indices)}")
    if fresh_indices != {0, 1}:
        critical_failures.append(f"test freshness indices {fresh_indices}")
    for ck in ck_checks:
        if not ck.get("ok"):
            critical_failures.append(f"checkpoint {ck['model']}: {ck.get('error')}")
        elif ck.get("model_name_in_ckpt") != ck["model"]:
            critical_failures.append(f"checkpoint name mismatch: {ck['model']}")

    device = get_device()
    return {
        "timestamp_utc": _utc_now(),
        "command": f"{sys.executable} {Path(__file__).resolve()}",
        "test_manifest": str(TEST_CSV),
        "test_samples": len(test_rows),
        "produce_classes_in_test": len(produce_indices),
        "freshness_classes_in_test": len(fresh_indices),
        "path_overlap_counts": {
            "train_val": len(train_paths & val_paths),
            "train_test": len(train_paths & test_paths),
            "val_test": len(val_paths & test_paths),
        },
        "cross_sha_groups": len(cross_sha),
        "checkpoints": ck_checks,
        "device": str(device),
        "preprocessing": "build_preprocess_transforms(test, augment=False)",
        "critical_failures": critical_failures,
        "status": "PASS" if not critical_failures else "FAIL",
        "_test_rows": test_rows,
    }


def evaluate_one(
    model_name: str,
    checkpoint_path: Path,
    test_rows: list,
    device: torch.device,
) -> dict:
    model, payload, device = load_model_from_checkpoint(checkpoint_path, device=device)
    image_size = int(payload.get("image_size", 224))
    mapping = load_label_mapping()
    produce_names = produce_class_names_lower(mapping)
    freshness_names = freshness_class_names_lower(mapping)

    loader = build_manifest_dataloader(
        test_rows,
        project_root=PROJECT_ROOT,
        transform=build_preprocess_transforms("test", image_size=image_size, augment=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        seed=0,
    )

    produce_true: list[int] = []
    produce_pred: list[int] = []
    freshness_true: list[int] = []
    freshness_pred: list[int] = []
    image_paths: list[str] = []
    latencies_ms: list[float] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.inference_mode():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_started = time.perf_counter()
            outputs = model(images)
            if device.type == "cuda":
                torch.cuda.synchronize()
            batch_ms = (time.perf_counter() - batch_started) * 1000.0
            bs = images.size(0)
            latencies_ms.extend([batch_ms / bs] * bs)

            produce_true.extend(batch["produce_label"].tolist())
            freshness_true.extend(batch["freshness_label"].tolist())
            produce_pred.extend(outputs["produce_logits"].argmax(dim=1).cpu().tolist())
            freshness_pred.extend(outputs["freshness_logits"].argmax(dim=1).cpu().tolist())
            image_paths.extend(batch["image_path"])
    eval_seconds = time.perf_counter() - started

    produce_scores = classification_scores(produce_true, produce_pred, produce_names)
    freshness_scores = classification_scores(freshness_true, freshness_pred, freshness_names)
    total_params, trainable = count_parameters(model)

    return {
        "model_name": model_name,
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": payload.get("epoch"),
        "checkpoint_best_val_mean_f1": payload.get("best_val_mean_f1"),
        "samples": len(test_rows),
        "eval_seconds": eval_seconds,
        "latency_ms": aggregate_latency_ms(latencies_ms),
        "parameters": total_params,
        "trainable_parameters": trainable,
        "produce": produce_scores,
        "freshness": freshness_scores,
        "mean_f1": mean_f1(produce_scores, freshness_scores),
        "raw": {
            "image_path": image_paths,
            "produce_true": produce_true,
            "produce_pred": produce_pred,
            "freshness_true": freshness_true,
            "freshness_pred": freshness_pred,
        },
    }


def _scores_for_json(task_scores: dict) -> dict:
    out = {k: v for k, v in task_scores.items() if k not in ("per_class", "confusion_matrix")}
    out["per_class"] = task_scores["per_class"]
    out["confusion_matrix"] = task_scores["confusion_matrix"]
    return out


def write_artifacts(pre: dict, results: list[dict], val_summaries: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CM_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)

    pre_md = REPORT_DIR / "phase14a_pre_evaluation_validation.md"
    pre_public = {k: v for k, v in pre.items() if not k.startswith("_")}
    lines = [
        "# Phase 14A — Pre-evaluation validation",
        "",
        f"**Timestamp (UTC):** {pre_public['timestamp_utc']}",
        f"**Status:** {pre_public['status']}",
        "",
        "## Command",
        f"`{pre_public['command']}`",
        "",
        "## Checks",
        f"- Test manifest: `{pre_public['test_manifest']}` ({pre_public['test_samples']} rows)",
        f"- Produce classes in test: {pre_public['produce_classes_in_test']}",
        f"- Freshness classes in test: {pre_public['freshness_classes_in_test']}",
        f"- Path overlap (train/val/test): {pre_public['path_overlap_counts']}",
        f"- Cross-split SHA-256 groups: **{pre_public['cross_sha_groups']}**",
        f"- Device: {pre_public['device']}",
        f"- Preprocessing: {pre_public['preprocessing']}",
        "",
        "## Checkpoints",
        "",
    ]
    for ck in pre_public["checkpoints"]:
        lines.append(f"- **{ck['model']}**: ok={ck.get('ok')} epoch={ck.get('epoch')} best_val_mean_f1={ck.get('best_val_mean_f1')}")
    if pre_public["critical_failures"]:
        lines.extend(["", "## Critical failures", ""] + [f"- {x}" for x in pre_public["critical_failures"]])
    pre_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    comparison_rows = []
    per_class_rows = []
    for res in results:
        name = res["model_name"]
        ps = res["produce"]
        fs = res["freshness"]
        val = val_summaries[name]
        comparison_rows.append(
            {
                "model": name,
                "test_produce_macro_f1": ps["f1_macro"],
                "test_freshness_macro_f1": fs["f1_macro"],
                "test_mean_macro_f1": res["mean_f1"],
                "test_produce_accuracy": ps["accuracy"],
                "test_freshness_accuracy": fs["accuracy"],
                "val_best_produce_macro_f1": val["produce_f1"],
                "val_best_freshness_macro_f1": val["freshness_f1"],
                "val_best_mean_macro_f1": val["mean_f1"],
                "delta_mean_f1_test_minus_val": res["mean_f1"] - val["mean_f1"],
                "eval_seconds": res["eval_seconds"],
                "latency_mean_ms": res["latency_ms"]["mean_ms"],
                "latency_median_ms": res["latency_ms"]["median_ms"],
                "parameters": res["parameters"],
                "samples": res["samples"],
            }
        )
        for class_name, stats in ps["per_class"].items():
            per_class_rows.append(
                {
                    "model": name,
                    "task": "produce",
                    "class": class_name,
                    **stats,
                }
            )
        for class_name, stats in fs["per_class"].items():
            per_class_rows.append(
                {
                    "model": name,
                    "task": "freshness",
                    "class": class_name,
                    **stats,
                }
            )

        mapping = load_label_mapping()
        produce_names = produce_class_names_lower(mapping)
        freshness_names = freshness_class_names_lower(mapping)
        raw = res["raw"]
        save_confusion_matrix(
            raw["produce_true"],
            raw["produce_pred"],
            produce_names,
            f"{name} test produce",
            CM_DIR / f"{name}_produce.png",
        )
        save_confusion_matrix(
            raw["freshness_true"],
            raw["freshness_pred"],
            freshness_names,
            f"{name} test freshness",
            CM_DIR / f"{name}_freshness.png",
        )
        pred_path = PRED_DIR / f"{name}_test_predictions.csv"
        with pred_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "image_path",
                    "produce_true",
                    "produce_pred",
                    "freshness_true",
                    "freshness_pred",
                ]
            )
            for i in range(len(raw["image_path"])):
                writer.writerow(
                    [
                        raw["image_path"][i],
                        raw["produce_true"][i],
                        raw["produce_pred"][i],
                        raw["freshness_true"][i],
                        raw["freshness_pred"][i],
                    ]
                )

    pd.DataFrame(comparison_rows).to_csv(REPORT_DIR / "phase14a_model_comparison.csv", index=False)
    pd.DataFrame(per_class_rows).to_csv(REPORT_DIR / "phase14a_per_class_metrics.csv", index=False)

    # Bar chart: test mean macro F1
    fig, ax = plt.subplots(figsize=(6, 4))
    df = pd.DataFrame(comparison_rows)
    ax.bar(df["model"], df["test_mean_macro_f1"], color=["#4c78a8", "#f58518", "#54a24b"])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Test mean macro F1")
    ax.set_title("Phase 14A — test mean macro F1")
    for i, row in df.iterrows():
        ax.text(i, row["test_mean_macro_f1"] + 0.005, f"{row['test_mean_macro_f1']:.4f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "test_mean_macro_f1.png", dpi=150)
    plt.close(fig)

    serializable = []
    for res in results:
        serializable.append(
            {
                k: v
                for k, v in res.items()
                if k != "raw"
            }
            | {
                "produce": _scores_for_json(res["produce"]),
                "freshness": _scores_for_json(res["freshness"]),
            }
        )
    RESULTS_JSON.write_text(
        json.dumps({"pre_validation": pre_public, "evaluations": serializable, "timestamp_utc": _utc_now()}, indent=2)
        + "\n",
        encoding="utf-8",
    )

    # Main report (generated from artifacts)
    write_main_report(comparison_rows, results, val_summaries, pre_public)


def write_main_report(comparison_rows: list, results: list, val_summaries: dict, pre_public: dict) -> None:
    ts = pre_public["timestamp_utc"]
    report_path = REPORT_DIR / "phase14a_test_evaluation.md"
    sections = [
        "# Phase 14A — Final Test Evaluation",
        "",
        f"**Completed (UTC):** {ts}",
        f"**Command:** `{pre_public['command']}`",
        f"**Device:** {pre_public['device']}",
        f"**Test manifest:** `{TEST_CSV}` ({pre_public['test_samples']} samples)",
        "",
        "Checkpoints evaluated **once** each in `eval` mode with **no test-time augmentation**. "
        "**No training** or checkpoint modification.",
        "",
        "## Executive summary",
        "",
    ]
    best = max(comparison_rows, key=lambda r: r["test_mean_macro_f1"])
    sections.append(
        f"Best **test** mean macro F1: **{best['model']}** ({best['test_mean_macro_f1']:.4f}). "
        "See validation vs test deltas below; small gaps do not rule out near-duplicate leakage (Phase 11 pHash)."
    )
    sections.append("")
    sections.append("## Test metrics (all models)")
    sections.append("")
    sections.append(
        "| Model | Produce acc | Produce macro F1 | Fresh acc | Fresh macro F1 | Mean macro F1 | Eval (s) | Latency mean (ms) | Latency median (ms) |"
    )
    sections.append("|-------|------------:|-----------------:|----------:|---------------:|--------------:|---------:|------------------:|--------------------:|")
    for row in comparison_rows:
        sections.append(
            f"| {row['model']} | {row['test_produce_accuracy']:.4f} | {row['test_produce_macro_f1']:.4f} | "
            f"{row['test_freshness_accuracy']:.4f} | {row['test_freshness_macro_f1']:.4f} | {row['test_mean_macro_f1']:.4f} | "
            f"{row['eval_seconds']:.1f} | {row['latency_mean_ms']:.3f} | {row['latency_median_ms']:.3f} |"
        )
    sections.extend(["", "## Validation (best checkpoint) vs test", ""])
    sections.append(
        "| Model | Val mean F1 (best ep) | Test mean F1 | Δ test−val | Val produce F1 | Test produce F1 | Val fresh F1 | Test fresh F1 |"
    )
    sections.append("|-------|----------------------:|-------------:|-----------:|---------------:|----------------:|-------------:|--------------:|")
    for row in comparison_rows:
        sections.append(
            f"| {row['model']} | {row['val_best_mean_macro_f1']:.4f} | {row['test_mean_macro_f1']:.4f} | "
            f"{row['delta_mean_f1_test_minus_val']:+.4f} | {row['val_best_produce_macro_f1']:.4f} | {row['test_produce_macro_f1']:.4f} | "
            f"{row['val_best_freshness_macro_f1']:.4f} | {row['test_freshness_macro_f1']:.4f} |"
        )

    sections.extend(["", "## Error analysis highlights", ""])
    for res in results:
        name = res["model_name"]
        per = res["produce"]["per_class"]
        weakest = sorted(per.items(), key=lambda x: x[1]["f1"])[:5]
        sections.append(f"### {name}")
        sections.append("Weakest produce classes (macro F1):")
        for cls, st in weakest:
            sections.append(f"- {cls}: F1={st['f1']:.4f}, support={st['support']}")
        fresh = res["freshness"]["per_class"]
        sections.append(
            f"- Freshness: Fresh F1={fresh['fresh']['f1']:.4f} (n={fresh['fresh']['support']}), "
            f"Rotten F1={fresh['rotten']['f1']:.4f} (n={fresh['rotten']['support']})"
        )
        sections.append("")

    sections.extend(
        [
            "## Limitations",
            "",
            "- Phase 11: **2,310** identical-pHash buckets span multiple splits; SHA-256 groups do not.",
            "- Single split / seed 42; one final test pass (no tuning on test).",
            "- Freshness44 domain only; no external validation.",
            "",
            "## Artifacts",
            "",
            "- `phase14a_model_comparison.csv`",
            "- `phase14a_per_class_metrics.csv`",
            "- `phase14a_confusion_matrices/`",
            "- `phase14a_predictions/`",
            "- `figures/phase14a/test_mean_macro_f1.png`",
            "- `phase14a_results.json`",
            "- `phase14a_pre_evaluation_validation.md`",
            "",
            "## QA",
            "",
            "See `phase14a_results.json` and unittest output from the evaluation run command log.",
            "",
            "**Phase 14B not started.** Test results were not used for training or checkpoint selection.",
        ]
    )
    report_path.write_text("\n".join(sections) + "\n", encoding="utf-8")


def qa_checks(results: list[dict], test_rows: list) -> list[str]:
    issues = []
    n = len(test_rows)
    for res in results:
        if res["samples"] != n:
            issues.append(f"{res['model_name']}: sample count {res['samples']} != {n}")
        for task in ("produce", "freshness"):
            cm = res[task]["confusion_matrix"]
            total = sum(sum(row) for row in cm)
            if total != n:
                issues.append(f"{res['model_name']} {task} CM total {total} != {n}")
            support_sum = sum(int(v["support"]) for v in res[task]["per_class"].values())
            if support_sum != n:
                issues.append(f"{res['model_name']} {task} support sum {support_sum} != {n}")
    paths_ref = results[0]["raw"]["image_path"]
    for res in results[1:]:
        if res["raw"]["image_path"] != paths_ref:
            issues.append(f"{res['model_name']} evaluated different image order/paths than custom_cnn")
    return issues


def load_val_summaries() -> dict:
    out = {}
    for model_name, _ in MODELS:
        summary_path = PROJECT_ROOT / "outputs/experiments" / model_name / "summary.json"
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        bv = data["best_validation"]
        out[model_name] = {
            "best_epoch": data["best_epoch"],
            "produce_f1": bv["produce_f1"],
            "freshness_f1": bv["freshness_f1"],
            "mean_f1": bv["mean_f1"],
        }
    return out


def main() -> int:
    pre = run_pre_validation()
    if pre["status"] != "PASS":
        pre_md = REPORT_DIR / "phase14a_pre_evaluation_validation.md"
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        pre_public = {k: v for k, v in pre.items() if not k.startswith("_")}
        pre_md.write_text(
            json.dumps(pre_public, indent=2) + "\n\nPRE-EVAL FAILED; evaluation not run.\n",
            encoding="utf-8",
        )
        print("PRE-EVALUATION FAILED:", pre["critical_failures"], file=sys.stderr)
        return 1

    test_rows = pre.pop("_test_rows")
    device = get_device()
    val_summaries = load_val_summaries()
    results = []
    for model_name, ck_path in MODELS:
        print(f"Evaluating {model_name}...", flush=True)
        results.append(evaluate_one(model_name, ck_path, test_rows, device))

    qa = qa_checks(results, test_rows)
    if qa:
        print("QA ISSUES:", qa, file=sys.stderr)
        return 1

    write_artifacts(pre, results, val_summaries)
    print("Phase 14A complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())