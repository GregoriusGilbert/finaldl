# Phase 14A — Final Test Evaluation

**Completed (UTC):** 2026-12-10T14:35:09Z  
**Evaluation command:**  
` .venv/bin/python scripts/run_phase14a_test_evaluation.py `  
(run from project root; full path recorded in `phase14a_pre_evaluation_validation.md`)

**Hardware:** CUDA (`device: cuda` in pre-validation)  
**Test manifest:** `data/splits/freshness44/test.csv` — **8,040** eligible samples  
**Checkpoints:** existing `outputs/experiments/<model>/best.pt` only — **not** modified.

Each checkpoint was evaluated **exactly once** with `model.eval()`, `torch.inference_mode()`, deterministic test preprocessing (`augment=False`), batch size 32, `num_workers=4`.

---

## 1. Executive summary

| Model | Test mean macro F1 | Val mean macro F1 (best ckpt) | Δ test − val |
|-------|-------------------:|------------------------------:|-------------:|
| Custom CNN | 0.9414 | 0.9422 | −0.0008 |
| ResNet18 | 0.9941 | 0.9943 | −0.0002 |
| **EfficientNet-B0** | **0.9953** | **0.9964** | **−0.0010** |

**Best on held-out test (mean macro F1): EfficientNet-B0.** ResNet18 is within **~0.0012** mean F1 on test. Custom CNN is **~0.054** behind on test.

Validation-to-test deltas are **small negative** (test slightly below best validation for all three). That pattern is **not** proof of absence of near-duplicate leakage (see §9); it only shows no catastrophic test drop in this single evaluation.

**Test data was not used for training, hyperparameter tuning, or checkpoint selection.**

---

## 2. Experiment configuration (evaluation)

| Item | Value |
|------|-------|
| Produce classes | 21 |
| Freshness classes | Fresh (0), Rotten (1) |
| Input size | 224×224 RGB, letterbox + ImageNet norm |
| Test augmentation | **Disabled** |
| Metrics | sklearn macro / weighted; mean F1 = (produce macro F1 + freshness macro F1) / 2 |
| Latency | Per-forward-pass GPU-synchronized batch time ÷ batch size (8040 samples) |

---

## 3. Pre-evaluation validation

Full record: [`phase14a_pre_evaluation_validation.md`](phase14a_pre_evaluation_validation.md) · JSON: `phase14a_results.json` → `pre_validation`.

| Check | Result |
|-------|--------|
| Test rows | **8040** |
| Produce / freshness class coverage in test | **21** / **2** |
| `image_path` overlap train∩val, train∩test, val∩test | **0** / **0** / **0** |
| SHA-256 `group_id` crossing splits | **0** groups |
| All test image paths readable | **PASS** (`verify_manifest_paths`) |
| Checkpoints present & `model_name` match | **PASS** (epochs 18 / 18 / 16) |

**Status: PASS** — evaluation proceeded.

---

## 4. Results per model (test set)

### 4.1 Custom CNN (`best.pt`, training best epoch 18)

| Task | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|------|----------|---------|---------|----------|------------|
| Produce | 0.9272 | 0.9041 | 0.9533 | **0.9239** | 0.9291 |
| Freshness | 0.9590 | 0.9592 | 0.9586 | **0.9588** | 0.9589 |
| **Mean macro F1** | — | — | — | **0.9414** | — |

- Samples: **8040** · Eval wall time: **30.9 s** · Params: **394,807**  
- Latency: mean **0.503 ms**, median **0.473 ms** per image (forward only)

### 4.2 ResNet18 (`best.pt`, training best epoch 18)

| Task | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|------|----------|---------|---------|----------|------------|
| Produce | 0.9953 | 0.9921 | 0.9933 | **0.9927** | 0.9953 |
| Freshness | 0.9955 | 0.9956 | 0.9954 | **0.9955** | 0.9955 |
| **Mean macro F1** | — | — | — | **0.9941** | — |

- Samples: **8040** · Eval wall time: **30.4 s** · Params: **11,188,311**  
- Latency: mean **0.530 ms**, median **0.516 ms**

### 4.3 EfficientNet-B0 (`best.pt`, training best epoch 16)

| Task | Accuracy | Macro P | Macro R | Macro F1 | Weighted F1 |
|------|----------|---------|---------|----------|------------|
| Produce | 0.9963 | 0.9930 | 0.9945 | **0.9937** | 0.9963 |
| Freshness | 0.9970 | 0.9971 | 0.9969 | **0.9970** | 0.9970 |
| **Mean macro F1** | — | — | — | **0.9953** | — |

- Samples: **8040** · Eval wall time: **33.2 s** · Params: **4,037,011**  
- Latency: mean **0.753 ms**, median **0.735 ms**

Per-class metrics and confusion matrices: `phase14a_per_class_metrics.csv`, `phase14a_confusion_matrices/<model>_produce.png` (21×21), `<model>_freshness.png` (2×2).

---

## 5. Training curve analysis (test phase)

Test evaluation produces **no training curves**. For **validation** learning dynamics during Phase 13, see `outputs/experiments/<model>/history.csv` and [`phase13_training_comparison.md`](phase13_training_comparison.md).

**Test-only observation:** All three models achieve high task accuracy on test; pretrained models are already strong relative to Custom CNN.

---

## 6. Overfitting / generalization (val best → test)

| Model | Val mean F1 @ best ckpt | Test mean F1 | Δ | Interpretation |
|-------|------------------------:|-------------:|--:|----------------|
| Custom CNN | 0.9422 | 0.9414 | −0.0008 | Stable generalization to test |
| ResNet18 | 0.9943 | 0.9941 | −0.0002 | Stable; tiny test drop |
| EfficientNet-B0 | 0.9964 | 0.9953 | −0.0010 | Stable; largest drop of the three, still <0.11% absolute |

Custom CNN **test** freshness macro F1 (**0.9588**) is **slightly above** its validation best (**0.9580**), while produce is slightly below — balanced net effect.

We do **not** interpret small val–test gaps as ruling out Phase 11 **pHash** near-duplicate risk.

---

## 7. Architecture comparison (test)

| Model | Test produce macro F1 | Test fresh macro F1 | Test mean macro F1 | Params | Eval (s) | Latency median (ms) |
|-------|----------------------:|--------------------:|-------------------:|-------:|---------:|---------------------:|
| Custom CNN | 0.9239 | 0.9588 | 0.9414 | 395K | 30.9 | 0.47 |
| ResNet18 | 0.9927 | 0.9955 | 0.9941 | 11.2M | 30.4 | 0.52 |
| EfficientNet-B0 | **0.9937** | **0.9970** | **0.9953** | 4.0M | 33.2 | 0.74 |

- **Transfer learning:** ResNet18 and EfficientNet-B0 dominate Custom CNN on test (~5.3 pts mean macro F1).
- **ResNet18 vs EfficientNet-B0:** Test mean F1 differs by **0.0012**; EfficientNet has **~3.7× fewer parameters** and **~3× smaller** `best.pt` than ResNet18 but **~1.4× slower** median forward latency in this benchmark.
- **Deployment:** No single winner on accuracy alone — EfficientNet leads test F1; ResNet18 is close with higher latency efficiency tradeoffs unresolved without app-level profiling.

---

## 8. EfficientNet-B0 high test score — investigation

| Question | Finding |
|----------|---------|
| Exact test metric / run | Mean macro F1 **0.9953496712106137** (full precision in `phase14a_model_comparison.csv`) |
| Produce vs freshness | Produce **0.9937**, freshness **0.9970** macro F1 on test |
| Per-class / CM | In CSV/PNG artifacts; e.g. weakest produce: **potato** F1 **0.9580** (support 174) |
| Val samples in training? | Training uses `train.csv` only; test paths **disjoint** from train/val (0 overlap) |
| Label alignment | `produce_logits` / `freshness_logits` argmax vs manifest indices (same as training engine) |
| Test augmentation | **Off** |
| Class weights | Not applied at inference; training weights were train-only (Phase 13) |
| Checkpoint selection | `best.pt` from **val** mean F1 epoch **16** — not chosen using test |
| pHash risk | **2,310** identical-pHash buckets still cross splits (Phase 11); can inflate **both** val and test |
| ResNet18 also ~99.4% test | High scores are **not** EfficientNet-specific |

**Conclusion:** Test scores are **consistent** with validation and with a highly separable in-domain test set. **Unresolved:** contribution of near-duplicate templates across splits; requires error analysis on unique groups or external data — **not** retraining.

---

## 9. Error analysis

### 9.1 Weakest produce classes (lowest test F1)

| Rank | Custom CNN | ResNet18 | EfficientNet-B0 |
|-----:|------------|----------|-------------------|
| 1 | mango 0.754 | potato 0.958 | potato 0.958 |
| 2 | potato 0.758 | mango 0.963 | jujube 0.967 |
| 3 | jujube 0.789 | carrot 0.982 | mango 0.983 |

**Recurring hard classes:** **potato**, **mango**, **jujube**, **carrot** (especially Custom CNN). Pretrained models still struggle most with **potato** and **jujube** (low support **60** for jujube).

### 9.2 Freshness

| Model | Fresh F1 (n=4215) | Rotten F1 (n=3825) |
|-------|------------------:|-------------------:|
| Custom CNN | 0.9611 | 0.9566 |
| ResNet18 | 0.9957 | 0.9953 |
| EfficientNet-B0 | 0.9972 | 0.9969 |

Imbalance is mild (~52% Fresh in test). Custom CNN shows more Fresh/Rotten confusion than pretrained models (see 2×2 matrices).

### 9.3 Cross-model patterns

Shared produce confusions involve **visually similar produce categories** and **low-support classes**. Pretrained backbones reduce but do not eliminate potato/jujube errors.

Predictions: `phase14a_predictions/<model>_test_predictions.csv` (paths + label indices only; no image copies).

---

## 10. Limitations

1. **pHash cross-split** (2,310 buckets) — documented Phase 11; SHA-256 separation **passed**.
2. **Single seed / split** (42); no confidence intervals.
3. **One-shot test eval** — no test-driven tuning (by policy).
4. **Freshness44 only** — no real-world / external validation.
5. **Latency** includes dataloader + GPU batching; not isolated CPU deployment profiling.
6. **Unit tests:** 31/34 passed; 3 errors in `test_training_pipeline` smoke test when CUDA weights meet CPU input (pre-existing env issue, unrelated to Phase 14A metrics).

---

## 11. QA checklist

| Check | Result |
|-------|--------|
| Metrics sourced from `phase14a_results.json` / engine output | **PASS** |
| Best-val vs test clearly separated | **PASS** (val from Phase 13 `summary.json`) |
| Confusion matrix cell sums = 8040 per model/task | **PASS** (script `qa_checks`) |
| Per-class support sums = 8040 per model/task | **PASS** |
| Same `image_path` order for all models | **PASS** |
| Manifests / checkpoints unmodified | **PASS** (read-only load) |
| Test not used in training | **PASS** |

---

## 12. Artifacts

| Path | Description |
|------|-------------|
| [`phase14a_pre_evaluation_validation.md`](phase14a_pre_evaluation_validation.md) | Pre-flight checks |
| [`phase14a_model_comparison.csv`](phase14a_model_comparison.csv) | Summary table |
| [`phase14a_per_class_metrics.csv`](phase14a_per_class_metrics.csv) | Per-class P/R/F1/support |
| [`phase14a_results.json`](phase14a_results.json) | Full metrics + confusion matrices |
| [`phase14a_confusion_matrices/`](phase14a_confusion_matrices/) | PNG matrices |
| [`phase14a_predictions/`](phase14a_predictions/) | Per-model prediction CSVs |
| [`figures/phase14a/test_mean_macro_f1.png`](figures/phase14a/test_mean_macro_f1.png) | Bar chart |
| [`figures/phase14a/val_vs_test_mean_f1.png`](figures/phase14a/val_vs_test_mean_f1.png) | Val vs test comparison |

---

**STOP — Phase 14B not started.** No Streamlit integration, no retraining, no test-based tuning. Await explicit approval for Phase 14B.