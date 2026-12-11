# Final Experiment Configuration — Freshness44 (Gate 3 + Gate 4 proposal)

**Status:** Planning only. Training, splits, and augmentation are **not** started.

**Academic goal:** Comparable multi-task runs across three CNN backbones on the same leakage-safe split, supporting analysis of transfer learning vs a custom from-scratch model ([`EXPERIMENT_DESIGN.md`](../../docs/EXPERIMENT_DESIGN.md)).

---

## Shared experimental contract

| Setting | Value | Notes |
|---------|-------|--------|
| Task A | **Produce classification** | 21 classes ([`label_mapping.json`](label_mapping.json)) |
| Task B | Freshness classification | 2 classes: Fresh, Rotten |
| MTL | Enabled | Shared backbone + two heads |
| Input | 224×224 RGB | Letterbox pad + bilinear resize |
| Eligible images | 53,612 | 4 paths excluded |
| Split | 70 / 15 / 15 | [`split_strategy.md`](split_strategy.md) — **not created** |
| Seed | 42 | Python, NumPy, PyTorch, split |
| Batch size | 32 | Reduce per-run only if OOM on GPU; log change |
| Epochs | 20 max | Early stopping patience **5** |
| Monitor | `val_mean_macro_f1` | Mean of produce + freshness macro F1 |
| Optimizer | **Adam** | Matches `foodguard.train`; `lr` per backbone |
| Weight decay | 1e-4 | Adam L2 |
| Scheduler | Cosine annealing | `T_max=epochs`, `eta_min=lr/100`, once/epoch — **proposed** (not in train loop yet) |
| Dropout (heads) | 0.3 | Before each linear layer |
| Loss | CE per task + class weights | See [`imbalance_strategy.md`](imbalance_strategy.md) |
| λ_produce / λ_freshness | 1.0 / 1.0 | Code keys: `fruit_loss_weight`, `freshness_loss_weight` until rename |

---

## Per-backbone settings

### 1. Custom CNN

| Field | Value |
|-------|-------|
| Architecture | `CustomCNN` — 4 conv stages → 256-d (`foodguard.models`) |
| Pretrained | **false** |
| Learning rate | **1e-3** |
| Normalization | ImageNet mean/std |
| Head output | 21 + 2 logits |

### 2. ResNet18

| Field | Value |
|-------|-------|
| Architecture | `resnet18` trunk, replace fc with identity, feature dim 512 |
| Pretrained | **true** (`ResNet18_Weights.IMAGENET1K_V1`) |
| Learning rate | **1e-4** |
| Normalization | ImageNet (weights metadata) |
| Head output | 21 + 2 logits |

### 3. EfficientNet-B0

| Field | Value |
|-------|-------|
| Architecture | `efficientnet_b0`, classifier replaced, feature dim 1280 |
| Pretrained | **true** (`EfficientNet_B0_Weights.IMAGENET1K_V1`) |
| Learning rate | **1e-4** |
| Normalization | ImageNet (weights metadata) |
| Head output | 21 + 2 logits |

**Fair comparison:** Only `model_name`, `learning_rate`, and `pretrained` differ (`partition_settings` test).

---

## Evaluation (test split — once per model)

- Produce: accuracy, macro P/R/F1, per-class P/R/F1, confusion matrix  
- Freshness: same  
- Mean macro F1 (both tasks)  
- Checkpoint: best `val_mean_macro_f1`  
- Optional: parameter count (`count_parameters`), inference latency on fixed batch (CPU/GPU documented)

Artifacts: `outputs/<model>/` per [`EVALUATION_PROTOCOL.md`](../../docs/EVALUATION_PROTOCOL.md).

---

## Config files

| File | Role |
|------|------|
| `configs/shared.json` | Shared hyperparameters + Gate 3 metadata pointers |
| `configs/custom_cnn.json` | LR 1e-3, pretrained false |
| `configs/resnet18.json` | LR 1e-4, pretrained true |
| `configs/efficientnet_b0.json` | LR 1e-4, pretrained true |

`label_map` in JSON remains `null` until training code loads the audited vocabulary; Gate 3 list is in `reports/dataset_preparation/label_mapping.json`. `load_experiment()` requires an audit report path to enable `multi_task: enabled` — use `reports/dataset_audit/freshness44_audit.md` when activating.

**produce class list (lowercase runtime convention proposed for code):**

`apple`, `banana`, `bellpepper`, `bitter_gourd`, `carrot`, `cucumber`, `grape`, `guava`, `jujube`, `kaki`, `lime`, `mango`, `orange`, `papaya`, `peach`, `pear`, `pomegranate`, `potato`, `strawberry`, `tomato`, `watermelon`

(freshness: `fresh`, `rotten`)

---

## Code conflicts (documented, not fixed in Phase 10)

| Location | Issue |
|----------|--------|
| `foodguard.config.FRUIT_CLASSES` | 8 prototype fruits |
| `foodguard/data.py` | `canonicalize_fruit`, `FruitDataset`, `create_split` tied to prototype list |
| `foodguard/models.py` | `num_fruits` parameter name |
| Metrics / train logs | `fruit_*` keys |
| `app/streamlit_app.py` | UI says “fruit” — **not modified** per phase rules |

Phase 11+ should wire manifest + 21-class produce vocabulary without changing Streamlit until a separate app gate.

---

## Adam vs AdamW

Current implementation uses **Adam**. Switching to AdamW is optional for Gate 4; if adopted, apply **identically** to all three models and update `configs/shared.json` + tests.

---

## Report rationale (course alignment)

The design supports structured comparison of:

1. **Custom CNN** (capacity baseline, trained from scratch on produce+freshness),  
2. **ResNet18** (classic transfer learning),  
3. **EfficientNet-B0** (efficient transfer learning),

with shared data, splits, metrics, and preprocessing — enabling analysis of behavior, limitations (class imbalance, vegetable diversity, label noise), and suitability for a produce freshness assistant. **No accuracy claims** are made before real runs.