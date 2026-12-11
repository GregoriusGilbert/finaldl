# FoodGuard AI — Experiment Design

Status: **proposed**. No Freshness44 training run has been started. The numbers below are the initial configuration, not a tuned result and not a measured score.

The machine-readable copy is `configs/shared.json` plus one file per backbone. `foodguard.experiments.load_experiment` merges them. `foodguard.train` still reads `TrainConfig` and does not yet apply the proposed scheduler.

## What stays the same

These fields are identical for Custom CNN, ResNet18, and EfficientNet-B0 so the comparison is about the backbone:

| Setting | Proposal | Where it lives |
|---|---|---|
| Resized input | 224×224 RGB | `image_size` 224. This is the tensor the model sees after padding and resize. It is not a measurement of Freshness44's native image sizes. |
| Batch size | 32 | Shared starting point. See the memory note below. |
| Optimizer | Adam | `weight_decay` 1e-4, applied as Adam's L2 penalty. |
| Loss | Cross-entropy | One term per task that the audit actually supports. |
| Task weights | 1.0 and 1.0 | Used only if both a category label and a freshness label exist. |
| Epoch budget | 20 | Maximum. Early stopping can end a run sooner. |
| Scheduler rule | Cosine annealing | Same rule for every model: `T_max` = epoch budget, `eta_min` = that model's learning rate / 100, stepped once per epoch. |
| Early stopping | Patience 5 | Stop when validation mean macro F1 does not improve. Patience 0 disables it. The current loop already does this. |
| Seed | 42 | Python, NumPy, PyTorch, and the split shuffle. |
| Split | 70 / 15 / 15 | One stratified split file for all three runs. Not created until the audit. |
| Dropout | 0.3 | On each head, before the linear layer. |
| Metrics | See [EVALUATION_PROTOCOL.md](EVALUATION_PROTOCOL.md) | Same metrics, same test split. |

Augmentation stays on the training split only: horizontal flip and mild color jitter. Validation, test, and the Streamlit upload use the deterministic pad, resize, and ImageNet normalization path.

## What may differ

| Setting | Custom CNN | ResNet18 | EfficientNet-B0 | Why it differs |
|---|---|---|---|---|
| Learning rate | 1e-3 | 1e-4 | 1e-4 | The custom network starts from random weights. The other two start from ImageNet weights, so the initial step is smaller. |
| ImageNet initialization | Off | On | On | There is no ImageNet checkpoint for the custom CNN. |
| Batch size, only if a run runs out of memory | 32 unless a real OOM forces a change | same | same | An 8 GB laptop GPU may not hold batch 32 for every backbone. If one run must use a smaller batch, record the new batch in that run's config. Do not quietly change its learning rate to compensate. Prefer keeping 32 if it fits. |
| Head width | Category count × freshness count from the audit | same counts | same counts | The linear layers change size with the label map. That is not a modeling choice. |

No other field is allowed to differ between the three runs. `partition_settings` is the check: after a load, only `model_name`, `learning_rate`, and `pretrained` vary.

## Loss and multi-task learning

Multi-task learning is **conditional**.

- If the audit shows each image has both a category and a fresh/rotten label, the loss is `1.0 * CE(category) + 1.0 * CE(freshness)`.
- If the audit supports only one label, train one head and one cross-entropy. Do not invent the missing label.
- The current code can emit two heads, and `build_model` already takes `num_fruits` and `num_freshness`. The defaults still point at the prototype list in `foodguard.config` (eight fruit names and fresh/rotten). That list is not the Freshness44 label map. `configs/shared.json` keeps `label_map` null and `multi_task` at `conditional` until an audit report file exists.

## Implemented today versus proposed

| Piece | State |
|---|---|
| Adam, the two learning rates, weight decay, dropout, epoch cap, patience, seed | Implemented in `TrainConfig` and aligned with the JSON files by unit test. |
| Early stopping on validation mean macro F1 | Implemented in `foodguard.train.fit`. |
| Cosine annealing | Proposed only. `foodguard.train` stores one learning rate for the whole run and never steps a scheduler. |
| Shared split file | Implemented as a loader, not yet built for Freshness44. |
| Label-dependent head sizes | The constructor accepts the counts. The training entry point still uses the prototype class tuples. |

## Unresolved

- Freshness44 class names, including whether vegetables stay in scope and whether `Grape` and `Grapes` are one class. See [DATASET.md](DATASET.md). The partial archive is not evidence.
- Native image sizes, corrupt files, and duplicate rate. Unknown until the zip is complete and audited.
- Whether both heads are trained.
- Whether batch 32 fits in GPU memory for EfficientNet-B0.
- Whether Gate 4 keeps Adam or switches to AdamW. The running code uses Adam.
- The installed PyTorch build inspected for this note is `2.15.0+cpu` (`torch.cuda.is_available()` is false). A reported training run needs a GPU build and must name the device. This design does not install or replace that environment.
