# Phase 15A — Repository Audit

**Date:** 2026-12-11  
**Scope:** Structure, paths, dependencies, legacy references, Git hygiene.

## Summary

| Area | Status |
|------|--------|
| Core package (`foodguard/`) | **PASS** |
| Application (`app/`) | **PASS** |
| Configs (`configs/`) | **PASS** |
| Tests (`tests/`) | **PASS** |
| Reports (`reports/`) | **PASS** |
| Docs (`docs/`) | **PASS** (some docs still describe pre-audit prototype) |
| Data on disk (`data/`) | **PASS** (gitignored) |
| Outputs (`outputs/`) | **PASS** (gitignored) |
| README accuracy (pre-15A) | **FAIL** — updated in Phase 15A |
| Git tracking vs working tree | **WARNING** — most code untracked on `main` |

## Directory inventory

| Path | Role | Notes |
|------|------|--------|
| `foodguard/` | Training, eval, checkpoints, inference, preprocessing | Primary code path |
| `app/streamlit_app.py` | Streamlit UI | EfficientNet default |
| `configs/*.json` | Train hyperparameters | `shared.json`, per-model configs |
| `tests/` | 45 unit/smoke tests | Includes `test_app_inference.py` |
| `scripts/` | Phase 13/14 runners, audit helpers | Present locally; **listed in `.gitignore`** |
| `data/raw/`, `data/splits/` | Freshness44 + manifests | **gitignored** |
| `outputs/experiments/` | `best.pt`, curves, CSV history | **gitignored** (`*.pt`) |
| `reports/` | Audits, experiment artifacts | Tracked when committed |
| `docs/` | Architecture, pipelines, status | `DEVELOPMENT_STATUS.md` current through 14B |
| `notebooks/train_colab.ipynb` | Colab-oriented notebook | Not verified in 15A |
| `.agents/`, `AGENTS.md`, `docs/agent-workflow/` | Agent workflow | **gitignored** |

## Required files — application path

| File | Status |
|------|--------|
| `app/streamlit_app.py` | Present |
| `foodguard/inference.py` | Present — format-2 checkpoints, `predict_image` |
| `foodguard/checkpoints.py` | Present |
| `foodguard/preprocessing.py` | Present |
| `outputs/experiments/efficientnet_b0/best.pt` | Present locally (not in Git) |
| `reports/dataset_preparation/label_mapping.json` | Present |

## Inference implementations

| Module | Purpose | Conflict? |
|--------|---------|-----------|
| `foodguard/inference.py` | App + format-2 load, `predict_image` | **Canonical for app** |
| `foodguard/checkpoints.load_model_from_checkpoint` | Shared loader | Used by inference |
| `foodguard/evaluate.py` | Legacy evaluate CLI | Uses old payload keys; not app path |
| `foodguard/train.py` | Still references `FRUIT_CLASSES` for legacy metrics strings | Parallel to manifest training engine |

No duplicate Streamlit inference stack found.

## Legacy 8-fruit references

Still present (intentional prototype / not removed in 15A):

- `foodguard/config.FRUIT_CLASSES` (8 names)
- `foodguard/data.py`, `foodguard/train.py` (folder-based demo)
- Several `docs/*.md` paragraphs noting prototype vs Freshness44

**Production experiment path** uses `produce_labels`, manifests, and 21-class heads. App uses checkpoint `produce_classes` / `label_mapping.json`.

## Hardcoded machine-specific paths

| Location | Issue |
|----------|--------|
| `reports/dataset_preparation/label_mapping.json` | `dataset_root` absolute path |
| `reports/dataset_audit/*.json`, `phase14a_results.json` | Absolute paths in metadata |

Manifest `image_path` values are **relative** to project root (portable). Reports may embed audit-machine paths only in metadata.

## Dependencies

- `requirements.txt` — lower bounds only (no exact pins).
- Local `.venv`: torch **2.6.0+cu124**, streamlit **1.68.0**, etc. (see `phase15a_reproducibility.md`).

## `.gitignore` review

Appropriate for secrets, venv, data, checkpoints (`*.pt`), zip archives.

**Warnings:**

- `scripts/` ignored — training/eval automation not visible on clone unless ignore rule changes.
- `data/` ignored — correct for size; README must document setup.
- `AGENTS.md`, `docs/agent-workflow/` ignored — agent-only.

## Repository size

~20 GiB working tree (dominated by local Freshness44 raw data). Git index on inspected clone: **10 tracked files** (documentation baseline); full project exists as untracked files.

## Missing / stale items (non-blocking)

- `data/README.md` stated splits "not created" — corrected in Phase 15A.
- Some design docs (`docs/METHODOLOGY.md`, etc.) still describe pre-Gate-3 uncertainty; README and `DEVELOPMENT_STATUS.md` are the operational source of truth for implemented work.

## Conclusion

Repository is **functionally complete** for local training, evaluation, and Streamlit inference. **Documentation baseline in Git lags the working tree**; README updated in 15A. No blocking missing modules on the critical path.