# FoodGuard AI — Methodology

No experiment has been run on Freshness44. This document is the plan. Measured results will be added only after training.

## 1. Dataset acquisition

Download Freshness44 (`siavash93/freshness44`) from Kaggle. Replace the current local file, which is not a readable zip, before the audit.

## 2. Dataset audit

Follow [DATASET.md](DATASET.md). Freeze the label map, including the decision on vegetables and on the `Grape` / `Grapes` names. If a folder cannot be parsed into both a category and a freshness condition, record it and do not invent the missing label.

## 3. Preprocessing

Planned geometry, already used by the local prototype:

- Apply EXIF orientation.
- Pad to a square so the whole item stays in frame.
- Resize to 224×224.
- Normalize with ImageNet mean and standard deviation.

Training augmentation is a horizontal flip and mild color jitter. Validation, test, and the uploaded photo use the deterministic path only.

## 4. Split

Create one stratified 70/15/15 split from the audited file list. Every model loads that split. A new split is created only when the team intentionally replaces the audit, not between model runs.

## 5. Model implementation

Three backbones are the candidates:

| Model | Initialization | Role |
|---|---|---|
| Custom CNN | Random | Small baseline. Four convolution stages with batch norm, ReLU, and pooling, then global average pooling. |
| ResNet18 | ImageNet | Transfer-learning candidate. |
| EfficientNet-B0 | ImageNet | Transfer-learning candidate. |

The local working copy already contains these three backbones. They are not in this documentation commit, and they have not been trained on Freshness44.

### Multi-task learning

Two heads are proposed when each image has both labels:

- Head 1: produce category.
- Head 2: freshness (`fresh` or `rotten`).

The loss is a weighted sum of two cross-entropy terms. The starting weights are 1.0 and 1.0.

This design depends on the audit. The partial folder names are compatible with it, but the full dataset is not confirmed. If the completed archive does not support both labels, the study records that limit and trains only the labels that exist.

The local prototype currently fixes the category head at eight fruit names. That list is not the Freshness44 observation and must be replaced by the audited vocabulary before a reported training run.

## 6. Training configuration

| Setting | Plan |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning rate | 1e-3 for the custom CNN, 1e-4 for the pretrained models, unless a run overrides it |
| Weight decay | 1e-4 |
| Selection | Highest validation mean macro F1 across the tasks that exist |
| Early stopping | Patience of 5 epochs |

The inspected local environment has a CPU build of PyTorch. Reported training runs should use the GPU environment the team chooses and should name that device.

## 7. Evaluation

For each task that was trained, on the held-out test split:

- Accuracy
- Macro precision, recall, and F1
- Confusion matrix

Also record training and validation loss, training duration, parameter count, and the mean latency of one image.

## 8. Comparison

Compare the three models only after each has a test evaluation on the same split. The comparison states the highest mean F1 and the lowest single-image latency separately. The deployed model is chosen by reading performance and cost together. A higher F1 does not automatically win if the model is much larger or slower.

## 9. Application integration

Load the chosen checkpoint in Streamlit. The class names shown to the user come from that checkpoint. The page keeps the 10 MB upload limit, rejects unreadable files, and shows the safety disclaimer.

The local page at http://127.0.0.1:8501 already has that interaction shape. It does not yet load a Freshness44 model.
