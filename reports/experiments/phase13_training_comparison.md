# Phase 13 — Training Results Comparison & Validation Analysis

**Phase:** 13.1 (analysis only)  
**Completed training (local):** 2026-12-10  
**Data:** Freshness44 manifests (`data/splits/freshness44/`), validation **8,043** images  
**Test set:** **not used** in any metric below.

## 1. Executive summary

All three Phase 13 runs finished successfully (`reports/experiments/logs/phase13_train_all.log`: `ALL MODELS COMPLETE` at 20:43 UTC+7).

| Model | Best epoch | Best val mean macro F1 | Params | Train time |
|-------|-----------:|-----------------------:|-------:|-----------:|
| Custom CNN | 18 | **0.9422** | 394,807 | 73.1 min |
| ResNet18 | 18 | **0.9943** | 11,188,311 | 53.6 min |
| EfficientNet-B0 | 16 | **0.9964** | 4,037,011 | 72.0 min |

Pretrained backbones (ResNet18, EfficientNet-B0) reached **~0.98+ validation mean macro F1 after epoch 1** and improved slowly. Custom CNN (from scratch) improved across all 20 epochs to **0.94** best validation mean F1.

**Checkpoint selection:** best `val_mean_macro_f1` = average of produce and freshness **macro** F1 (`foodguard/metrics.py::mean_f1`).  
**EfficientNet “~0.9954”:** that value is the **final epoch (20)** validation mean macro F1 (**0.9954**). The **selected best checkpoint** is **epoch 16** at **0.9964** (see §8).

No test-set evaluation was performed. High validation scores warrant caution given documented **pHash near-duplicate cross-split** risk (Phase 11); identical SHA-256 groups are split-clean.

## 2. Experiment configuration

Shared settings (from each `summary.json` → `config`):

| Setting | Value |
|---------|-------|
| Manifests | `data/splits/freshness44/` |
| Label mapping | `reports/dataset_preparation/label_mapping.json` (21 produce + 2 freshness) |
| Batch size | 32 |
| Max epochs | 20 |
| Early stopping patience | 5 |
| Early stopped? | **No** (all ran 20 epochs) |
| Seed | 42 |
| Optimizer | Adam, weight decay 1e-4 |
| LR | Custom CNN **1e-3**; ResNet18 / EfficientNet-B0 **1e-4** |
| Scheduler | CosineAnnealingLR (`T_max=epochs`, `eta_min=lr/100`) |
| Loss | Weighted CE per task (λ = 1.0 / 1.0) |
| Class weights | Inverse frequency from **train manifest only** |
| Train augmentation | **On** (`run_metadata.json`: `augment_train: true`) |
| Val augmentation | **Off** (`build_preprocess_transforms(..., augment=False)` for validation) |
| Monitor / checkpoint | `val_mean_f1` (macro produce + macro freshness) / 2 |
| Outputs | `outputs/experiments/<model>/` |

`custom_cnn` does **not** use ImageNet pretraining (`training_engine`: pretrained disabled when `model_name == "custom_cnn"`), though `config.pretrained` in JSON reflects CLI default.

## 3. Hardware and environment

Recorded at training time (artifacts + environment notes):

| Item | Value |
|------|-------|
| Device | `cuda` (all `summary.json`) |
| Peak GPU memory (training loop) | Custom CNN **1085 MB**; ResNet18 **859 MB**; EfficientNet-B0 **2803 MB** |
| GPU (project environment) | NVIDIA GeForce RTX 4060 Laptop (~8 GB VRAM) |
| PyTorch | 2.6.0+cu124 (install used for Phase 13) |

Inference latency was **not** measured in Phase 13 (no logged benchmarks).

## 4. Results per model

Metrics below are from **`summary.json`** (`best_validation` = metrics at **best epoch**) and **`history.csv`** row **epoch 20** (**last epoch**).  
Macro = unweighted mean over classes (sklearn `average="macro"`).

### 4.1 Custom CNN

**Run status:** `summary.json`, `history.csv` (20 rows), `best.pt`, `run_metadata.json`, log `reports/experiments/logs/custom_cnn.log`.

#### Best epoch (18) — checkpoint selection

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9283 | 0.9054 | 0.9574 | **0.9264** |
| Freshness | 0.9581 | 0.9583 | 0.9577 | **0.9580** |
| **Mean macro F1** | — | — | — | **0.9422** |

Val losses at best epoch: total **0.3530** (produce **0.2259**, freshness **0.1271**).

#### Last epoch (20)

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9270 | 0.9050 | 0.9575 | **0.9268** |
| Freshness | 0.9571 | 0.9580 | 0.9563 | **0.9569** |
| **Mean macro F1** | — | — | — | **0.9418** |

| | Value |
|--|------:|
| Training duration | 4385.6 s (**73.1 min**) |
| Parameters | 394,807 |
| `best.pt` size | ~4.8 MB |
| Early stopped | false |

### 4.2 ResNet18

#### Best epoch (18)

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9954 | 0.9932 | 0.9944 | **0.9938** |
| Freshness | 0.9948 | 0.9949 | 0.9947 | **0.9948** |
| **Mean macro F1** | — | — | — | **0.9943** |

Val losses at best epoch: total **0.0403** (produce **0.0184**, freshness **0.0219**).

#### Last epoch (20)

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9954 | 0.9927 | 0.9944 | **0.9936** |
| Freshness | 0.9947 | 0.9948 | 0.9945 | **0.9946** |
| **Mean macro F1** | — | — | — | **0.9941** |

| | Value |
|--|------:|
| Training duration | 3217.2 s (**53.6 min**) |
| Parameters | 11,188,311 |
| `best.pt` size | ~134.4 MB |
| Early stopped | false |

### 4.3 EfficientNet-B0

#### Best epoch (16) — **selected checkpoint**

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9973 | 0.9961 | 0.9961 | **0.9961** |
| Freshness | 0.9966 | 0.9967 | 0.9965 | **0.9966** |
| **Mean macro F1** | — | — | — | **0.9964** |

Val losses at best epoch: total **0.0260** (produce **0.0105**, freshness **0.0155**).

#### Last epoch (20) — matches “~0.9954” headline

| Task | Accuracy | Macro P | Macro R | Macro F1 |
|------|----------|---------|---------|----------|
| Produce | 0.9966 | 0.9943 | 0.9956 | **0.9949** |
| Freshness | 0.9959 | 0.9960 | 0.9958 | **0.9959** |
| **Mean macro F1** | — | — | — | **0.9954** |

| | Value |
|--|------:|
| Training duration | 4321.9 s (**72.0 min**) |
| Parameters | 4,037,011 |
| `best.pt` size | ~48.9 MB |
| Early stopped | false |

### 4.4 Missing artifacts (explicit)

| Artifact | Status |
|----------|--------|
| Per-class validation metrics (training run) | **Not saved** (`classification_scores` computes `per_class` but training loop only logs macro aggregates) |
| Confusion matrices (training run) | **Not saved** |
| Test-set metrics | **Not computed** (by design) |

## 5. Training curve analysis

Source: `outputs/experiments/<model>/history.csv`. Plots: `reports/experiments/figures/` (and duplicate curves under each run dir: `loss_curve.png`, `f1_curve.png`).

### 5.1 Validation mean macro F1 progression (selected points)

| Model | Epoch 1 | Epoch 5 | Best epoch | Epoch 20 |
|-------|--------:|--------:|-----------:|---------:|
| Custom CNN | 0.7468 | 0.8532 | **0.9422** (18) | 0.9418 |
| ResNet18 | 0.9817 | 0.9896 | **0.9943** (18) | 0.9941 |
| EfficientNet-B0 | 0.9800 | 0.9937 | **0.9964** (16) | 0.9954 |

### 5.2 Loss behavior

- **Custom CNN:** Train and val losses decrease steadily (epoch 1 train total loss **1.983** → epoch 20 **~0.35** val). Val task losses remain above train at best epoch (produce / freshness), consistent with augmentation and dropout on train only.
- **ResNet18 / EfficientNet-B0:** Very low val losses by mid-training (e.g. EfficientNet val total **0.104** at epoch 1 → **0.026** at best). Train losses track slightly below val (small generalization gap).

### 5.3 Learning rate

Cosine schedule applied per epoch; epoch 1 LR ≈ **9.94e-4** (Custom CNN) and ≈ **9.95e-5** (1e-4 backbones) from `history.csv` `learning_rate` column, decaying toward `lr/100` by epoch 20.

### 5.4 Stability

Largest single-epoch **drop** in `val_mean_f1` (history):

| Model | Max drop | Max rise |
|-------|---------:|---------:|
| Custom CNN | −0.0092 | +0.0423 |
| ResNet18 | −0.0025 | +0.0034 |
| EfficientNet-B0 | −0.0019 | +0.0077 |

Pretrained models show **stable** validation curves after epoch 1. Custom CNN shows larger early gains and modest late-epoch oscillation (best at 18, slight decline by 20).

## 6. Overfitting analysis

Train vs validation **macro F1 gap** (train − val) at **best epoch** and **last epoch**:

| Model | Produce gap (best) | Freshness gap (best) | Produce gap (last) | Freshness gap (last) |
|-------|-------------------:|---------------------:|-------------------:|---------------------:|
| Custom CNN | **−0.0189** | **−0.0188** | −0.0149 | −0.0142 |
| ResNet18 | +0.0060 | +0.0051 | +0.0063 | +0.0051 |
| EfficientNet-B0 | +0.0027 | +0.0026 | +0.0042 | +0.0036 |

**Custom CNN:** Validation F1 **higher** than training F1 → **not** classical overfitting; explained by **train-only augmentation + dropout** and eval on clean val images.

**ResNet18 / EfficientNet-B0:** Small positive gap (train slightly above val) → **mild** overfitting signal, but val metrics remain within **~0.001–0.007** of train F1; no collapse on validation.

**Underfitting:** Not observed for pretrained models (high val F1 from epoch 1). Custom CNN shows learning progression (0.75 → 0.94 val mean F1) — not stuck at chance.

**Convergence:** All three largely plateau after ~10–15 epochs; best checkpoints at epochs **16–18**.

## 7. Architecture comparison

| Model | Val produce macro F1 (best) | Val freshness macro F1 (best) | Val mean macro F1 (best) | Best epoch | Params | Train time | `best.pt` |
|-------|----------------------------:|------------------------------:|-------------------------:|-----------:|-------:|-----------:|----------:|
| Custom CNN | 0.9264 | 0.9580 | 0.9422 | 18 | 395K | 73.1 min | 4.8 MB |
| ResNet18 | 0.9938 | 0.9948 | 0.9943 | 18 | 11.2M | 53.6 min | 134 MB |
| EfficientNet-B0 | 0.9961 | 0.9966 | **0.9964** | 16 | 4.0M | 72.0 min | 49 MB |

**Custom CNN vs transfer learning:** Large gap (~**0.052** mean macro F1 vs EfficientNet best). From-scratch model is much smaller and faster to load but does not match pretrained feature quality on this dataset.

**ResNet18 vs EfficientNet-B0:** EfficientNet best mean F1 higher by **~0.0021**; produce/freshness both slightly higher. ResNet18 trained **~19 min faster** with **2.8×** more parameters and **2.7×** larger checkpoint — worse deployment footprint without clear accuracy advantage on **validation**.

**Meaningfulness:** Differences among pretrained models are **small on validation** (<0.3% mean F1) but Custom CNN is **clearly behind**. Without test-set evaluation and given pHash leakage risk, we **do not** crown a production winner on accuracy alone.

**Inference latency:** Not measured in Phase 13.

## 8. EfficientNet-B0 high-score investigation

### 8.1 Confirm metric and epoch

- **Reported ~0.9954:** `history.csv` epoch **20** → `val_mean_f1` = **0.9953966399367207** (log: `Epoch 20 … val mean F1 0.9954`).
- **Checkpoint metric:** `summary.json` → `best_val_mean_f1` = **0.9963500023038898** at **`best_epoch`: 16** (produce F1 **0.9961**, freshness F1 **0.9966**).
- Definition: **`(produce_macro_f1 + freshness_macro_f1) / 2`** (`foodguard/metrics.py::mean_f1`).

### 8.2 Produce vs freshness

At best epoch 16, both tasks are uniformly high; freshness macro F1 slightly above produce (**0.9966** vs **0.9961**). Same pattern at epoch 20.

### 8.3 Per-class metrics & confusion matrices

**Not available** from training artifacts. Training loop does not persist `per_class` or confusion matrices (only macro aggregates in `history.csv`). **Cannot** verify rare-class behavior or systematic confusions from Phase 13 outputs alone.

### 8.4 Validation not used for training

- Training dataloader: `splits["train"]` only (`foodguard/training_engine.py`).
- Validation used for **epoch metrics** and **checkpoint selection** only (no gradient steps).
- No evidence in code of val samples being added to train for this run.

### 8.5 Label / prediction alignment

- Targets: `produce_label`, `freshness_label` from manifest indices.
- Predictions: `argmax` on `produce_logits`, `freshness_logits`.
- Metrics: `classification_scores(..., produce_names)` with label indices `0 … num_classes-1`.

No obvious swapped-head bug in the training path reviewed.

### 8.6 Validation augmentation

`build_preprocess_transforms("validation", augment=False)` — deterministic letterbox + ImageNet norm only.

### 8.7 Class weights

`training_label_counts(splits["train"])` only; same weight vectors across all three models in `summary.json`. Documented in `run_metadata.json` as `inverse_frequency_from_train_only`.

### 8.8 Checkpoint selection

`best.pt` updated when `val_metrics["mean_f1"]` improves (`training_engine.py`). EfficientNet `best.pt` corresponds to epoch **16** (`best_val_mean_f1` in checkpoint payload when loaded).

### 8.9 Phase 11 pHash cross-split limitation

[`split_validation_report.md`](../dataset_preparation/split_validation_report.md):

- SHA-256 groups: **no cross-split leakage** (PASS).
- **2,310** identical-**pHash** buckets touch multiple splits; largest bucket **479** images (Pear Fresh).

Visually near-duplicate images in **train** can make **validation** easier without violating SHA grouping. This is a **documented residual risk** and can **inflate validation** macro F1, especially for pretrained models that latch on quickly (epoch 1 val mean F1 already **0.980** for EfficientNet).

### 8.10 Interpretation (not retrained, not dismissed)

| Hypothesis | Evidence |
|------------|----------|
| True strong generalization on val | High scores, stable curves, small train–val gap |
| Task / dataset is easy (studio-like classes) | Very high accuracy on both tasks; freshness nearly separable |
| Near-duplicate leakage (pHash) | Documented cross-split buckets; cannot quantify impact without audit on misclassified set |
| Metric / code bug | Code path consistent; no per-class dump to double-check |
| Test set peeking | **No** — test manifest not used in training code path |

**Unresolved:** Whether **0.996** validation mean F1 will hold on **held-out test** (Phase 14) or drop materially if pHash neighbors dominate errors.

**Note:** ResNet18 achieves **0.9943** best val mean F1 — similarly high; the phenomenon is **not unique** to EfficientNet.

## 9. Limitations

1. **Validation-only** metrics; test set untouched (correct for this phase).
2. **No per-class / confusion-matrix** exports from training runs.
3. **pHash cross-split** documented; not re-audited during Phase 13.
4. **Single seed / single split** — no variance estimates.
5. **Macro F1** treats rare produce classes equally; **weighted** metrics differ (not logged).
6. Monitoring via live logs printed **val F1 only**; full losses require `history.csv`.

## 10. Recommendations for final evaluation (Phase 14+)

1. Run **test-set evaluation** once using frozen `best.pt` per model (`foodguard/evaluation_engine` / manifest test split) — report macro and **per-class** metrics + confusion matrices.
2. Compare **validation vs test** drop; if large, prioritize pHash / duplicate analysis on errors.
3. Optional: **inference latency** and memory on target hardware (RTX 4060 / CPU).
4. Do **not** select deployment model on validation mean F1 alone; include test F1, rare-class recall, and operational cost.
5. Consider **efficiency**: EfficientNet-B0 vs ResNet18 tradeoff (accuracy gap <0.25% val, size 49 MB vs 134 MB).

---

## Appendix A — Figures

| File | Description |
|------|-------------|
| `figures/comparison_val_mean_f1.png` | Val mean macro F1 vs epoch, all models |
| `figures/custom_cnn_loss.png` | Custom CNN train/val task losses |
| `figures/custom_cnn_val_f1.png` | Custom CNN val macro F1 curves |
| `figures/resnet18_loss.png` | ResNet18 train/val task losses |
| `figures/resnet18_val_f1.png` | ResNet18 val macro F1 curves |
| `figures/efficientnet_b0_loss.png` | EfficientNet-B0 train/val task losses |
| `figures/efficientnet_b0_val_f1.png` | EfficientNet-B0 val macro F1 curves |

## Appendix B — Run completion log

```
[2026-12-10T17:24:36+07:00] START custom_cnn
[2026-12-10T18:37:51+07:00] DONE custom_cnn
[2026-12-10T18:37:51+07:00] START resnet18
[2026-12-10T19:31:33+07:00] DONE resnet18
[2026-12-10T19:31:33+07:00] START efficientnet_b0
[2026-12-10T20:43:41+07:00] DONE efficientnet_b0
[2026-12-10T20:43:41+07:00] ALL MODELS COMPLETE
```