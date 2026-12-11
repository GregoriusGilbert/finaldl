# FoodGuard AI

FoodGuard AI is a BINUS University Deep Learning (COMP6826001) project. A Streamlit web app classifies **produce type** (21 classes) and **freshness** (Fresh / Rotten) from a single photo using a multi-task PyTorch model trained on the [Freshness44](https://www.kaggle.com/datasets/siavash93/freshness44) dataset.

Predictions are **decision support only** — they do not certify food safety.

## Features

- Upload JPG, JPEG, or PNG (validated size and decode).
- Multi-task inference: produce category, freshness, and confidence scores.
- Top-3 produce predictions (EfficientNet-B0 application model).
- Shared preprocessing: RGB decode, letterbox pad, 224×224, ImageNet normalization.
- Three trained backbones for comparison: Custom CNN, ResNet18, EfficientNet-B0.

## Architecture

- **Backbone:** Custom CNN, ResNet18, or EfficientNet-B0 (ImageNet-pretrained for transfer models).
- **Heads:** Two linear heads on shared features — 21 produce logits, 2 freshness logits.
- **Loss:** Weighted multi-task cross-entropy during training.
- **Application model:** EfficientNet-B0 (`outputs/experiments/efficientnet_b0/best.pt`).

See [docs/MODEL_ARCHITECTURE.md](docs/MODEL_ARCHITECTURE.md) and [docs/TRAINING_PIPELINE.md](docs/TRAINING_PIPELINE.md).

## Dataset

- **Source:** Freshness44 (`siavash93/freshness44`).
- **Eligible images:** 53,612 (4 paths excluded per Gate 3).
- **Splits:** 70 / 15 / 15, seed **42** — manifests under `data/splits/freshness44/`.
- **Labels:** 21 produce classes, 2 freshness classes — see `reports/dataset_preparation/label_mapping.json`.

Setup and download instructions: [data/README.md](data/README.md). Audit: `reports/dataset_audit/freshness44_audit.md`.

## Requirements

- Python **3.12** (see `.python-version`)
- CUDA optional (training and inference use GPU when available)
- Dependencies: [requirements.txt](requirements.txt) — PyTorch, torchvision, Streamlit, Pillow, OpenCV, scikit-learn, etc.

## Installation

```bash
cd "Deep Learning Project (Food Guard Ai)"
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place Freshness44 under `data/raw/freshness44/` per [data/README.md](data/README.md). Train/val/test CSVs are expected at `data/splits/freshness44/` for training and evaluation scripts.

## Model checkpoints

Checkpoints are **not** committed (see `.gitignore`). After Phase 13 training, place or keep:

| Model | Path |
|--------|------|
| Custom CNN | `outputs/experiments/custom_cnn/best.pt` |
| ResNet18 | `outputs/experiments/resnet18/best.pt` |
| EfficientNet-B0 (app) | `outputs/experiments/efficientnet_b0/best.pt` |

Format: checkpoint **v2** (`foodguard.checkpoints`) with produce/freshness class lists and ImageNet norm metadata.

## Run the application

From the project root with `.venv` active:

```bash
streamlit run app/streamlit_app.py
```

Default checkpoint: EfficientNet-B0. Override via the sidebar path if needed.

## Training and evaluation

Training (manifest-based, one model at a time):

```bash
.venv/bin/python -m foodguard.train --model efficientnet_b0 --output-dir outputs/experiments
```

Sequential all models (local script): `scripts/run_phase13_training.sh`.

Test-set evaluation (Phase 14A, no retrain):

```bash
.venv/bin/python scripts/run_phase14a_test_evaluation.py
```

**Reported test mean macro F1 (8,040 test images):** Custom CNN 0.9414, ResNet18 0.9941, EfficientNet-B0 **0.9953**. Details: `reports/experiments/phase14a_test_evaluation.md`.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Includes preprocessing, metrics, manifest dataset, app inference (with real checkpoint when present), and training-pipeline smoke tests.

## Project layout

```text
app/streamlit_app.py          # Streamlit UI
foodguard/                    # Training, eval, inference, preprocessing
configs/                      # Per-model training JSON
data/                         # Raw data and split manifests (gitignored)
outputs/experiments/          # Checkpoints and run logs (gitignored)
reports/                      # Audits, experiments, QA
tests/                        # Unit and integration tests
docs/                         # Design and pipeline documentation
```

## Status and documentation

- Development snapshot: [docs/DEVELOPMENT_STATUS.md](docs/DEVELOPMENT_STATUS.md)
- Phase 15A QA: `reports/qa/phase15a_final_qa_report.md`
- Legacy prototype helpers (`foodguard.data`, `FRUIT_CLASSES` in config) remain for folder-based demos; **Freshness44 experiments use manifest splits and `produce_labels`.**

## Known limitations

- pHash cross-split overlap risk documented in dataset preparation (Phase 11).
- `label_mapping.json` and some audit JSON files contain machine-absolute `dataset_root` paths; manifests use relative `image_path` from project root.
- Browser UI was not fully exercised in automated QA; server startup and inference paths are covered by tests and CLI smoke checks.

## License

Course project — dataset license CC-BY-SA-4.0 per Kaggle metadata. Repository license not finalized.