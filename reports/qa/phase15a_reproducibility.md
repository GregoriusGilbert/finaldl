# Phase 15A — Reproducibility and Environment

**Date:** 2026-12-11  
**Machine audited:** Linux, Intel i7-13620H, NVIDIA RTX 4060 Laptop GPU (~8 GB VRAM)

## Python

| Item | Value |
|------|--------|
| Version | **3.12.16** (`.python-version`, `.venv`) |
| Virtual env | `.venv/` (gitignored) |

## Installed versions (local `.venv`, 2026-12-11)

| Package | Version |
|---------|---------|
| torch | 2.6.0+cu124 |
| torchvision | 0.21.0+cu124 |
| streamlit | 1.68.0 |
| pillow | 13.0.0 |
| numpy | 2.5.4 |
| pandas | 3.1.2 |
| scikit-learn | 1.9.1 |

`requirements.txt` specifies minimum versions only (`torch>=2.2`, etc.). For strict reproduction, record `pip freeze` alongside commits or add a lockfile in a later phase.

## Random seeds

| Use | Seed |
|-----|------|
| Train/val/test split | **42** (`data/splits/freshness44/`, Gate 3) |
| Training | Per `foodguard.config` / `TrainConfig` (see run_metadata in each experiment dir) |

Checkpoints and Phase 14A results were **not** regenerated in 15A.

## Configuration files

| File | Role |
|------|------|
| `configs/shared.json` | Shared train settings |
| `configs/custom_cnn.json`, `resnet18.json`, `efficientnet_b0.json` | Model-specific |
| `.streamlit/config.toml` | Upload limit / theme (secrets.toml gitignored) |

## Commands (verified against repository)

| Action | Command |
|--------|---------|
| Install deps | `pip install -r requirements.txt` |
| Train one model | `.venv/bin/python -m foodguard.train --model <name> --output-dir outputs/experiments` |
| Train all (script) | `scripts/run_phase13_training.sh` |
| Test evaluation | `.venv/bin/python scripts/run_phase14a_test_evaluation.py` |
| Streamlit app | `streamlit run app/streamlit_app.py` (project root) |
| Unit tests | `.venv/bin/python -m unittest discover -s tests -v` |
| CLI entry help | `.venv/bin/python -m foodguard` |

Phase 13 script uses: batch 32, workers 4, epochs 20, patience 5 (see `scripts/run_phase13_training.sh`).

## Data prerequisites

1. Freshness44 extracted to `data/raw/freshness44/Freshness44/` (see `data/README.md`).
2. Manifests in `data/splits/freshness44/` (train/validation/test CSVs).
3. Checkpoints under `outputs/experiments/*/best.pt` after training (not in Git).

## Device behavior

- `foodguard.device.get_device()` selects CUDA when available.
- Inference moves input tensors to the selected device (`predict_image`).
- Tests may pass explicit `device=torch.device("cpu")` for portability.

## Artifacts for reproduction

| Artifact | Path |
|----------|------|
| Training summaries | `outputs/experiments/*/summary.json`, `history.csv` |
| Test metrics | `reports/experiments/phase14a_results.json` |
| Label map | `reports/dataset_preparation/label_mapping.json` |
| Split validation | `reports/dataset_preparation/split_validation_report.md` |

## Conclusion

**PASS** — Commands and layout match implemented code. Exact package versions depend on install date; document `pip freeze` for submission bundle.