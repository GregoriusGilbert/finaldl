# Phase 16A — V1 Dataset & Label Mapping Audit (V2 Planning)

**Date:** 2026-12-11  
**Mode:** READ-ONLY — no V1 artifacts modified.  
**Purpose:** Baseline for FoodGuard AI V2 (50 produce classes, open-set, embeddings).

---

## Executive summary

| Area | Status |
|------|--------|
| V1 label mapping (21 + Fresh/Rotten) | **Confirmed** — Gate 3 approved |
| Freshness44 eligible pool | **53,612** images |
| Splits (seed 42) | **Confirmed** — 70/15/15 |
| V1 EfficientNet-B0 | **21 + 2** heads, **1,280-d** backbone features |
| ImageNet EfficientNet-B0 weights | **Cached locally** (~21.4 MB) |
| Dedicated embedding pipeline in repo | **None** (forward pass feasible) |
| Proposed V2 taxonomy | **50 classes** — see CSV (proposal only) |

---

## Step A — Existing label mapping

### Confirmed facts

- **Source of truth:** `reports/dataset_preparation/label_mapping.json` and [`label_mapping.md`](../dataset_preparation/label_mapping.md).
- **Produce classes:** 21 (canonical English names, ASCII-sorted indices 0–20).
- **Freshness:** `Fresh` (0), `Rotten` (1).
- **Label derivation:** Folder name `{Produce}_{Fresh|Rotten}` only — no visual labeling.
- **Grape merge:** `Grapes_*` (400) + `Grape_*` (515) → canonical **Grape** (915 eligible).
- **Exclusions:** 4 images (2 SHA-256 cross-class Carrot Fresh/Rotten conflicts) — `excluded_samples.csv`.

Full V1 table (machine-readable): [`phase16a_existing_label_mapping.csv`](phase16a_existing_label_mapping.csv).

### Index ordering

Stable **ASCII ascending** on canonical produce name after merge. This order is baked into manifests, checkpoint `produce_classes`, and training.

### Duplicates / naming issues (confirmed)

| Issue | Evidence | V2 implication |
|-------|----------|----------------|
| Grape vs Grapes | Merged in Gate 3 | Do not reintroduce duplicate synonym class |
| Bellpepper spelling | Dataset folder name | UI may show “Bell Pepper”; keep canonical mapping documented |
| Kaki | Dataset label (persimmon) | Indonesian “Kesemak”; not kaki fruit confusion |
| Tomato | Culinary vegetable in V1 | Botanical fruit — document for taxonomy |
| Orange | Single class | Mandarin/tangerine not distinguished in V1 |
| No alias table in JSON | Only folder mappings | V2 needs explicit synonym policy |

### Ambiguous / retention notes

- **Retain all 21 in V2 taxonomy proposal** — they are the only classes with measured Freshness44 counts and trained V1 heads.
- **Watermelon (201)** and **Jujube (400)** are smallest; still retained but need external data for balance.
- **Pomegranate (7,527)** dominates (~37× Watermelon); stratified sampling and class weights required in V2.

### Assumptions (not verified in 16A)

- Indonesian names in CSV follow common grocery usage; not validated against course locale requirements.

---

## Step B — Existing dataset

### Confirmed facts

| Metric | Value | Source |
|--------|------:|--------|
| Raw images | 53,616 | `freshness44_audit.md` |
| Excluded (exact cross-class dupes) | 4 | `excluded_samples.csv` |
| **Eligible** | **53,612** | `label_mapping.md` |
| Class folders (raw) | 44 | Audit |
| Train / val / test | 37,529 / 8,043 / 8,040 | `split_summary.json` |
| Split seed | 42 | Manifest metadata |
| Corrupted images (audit) | 0 | Audit |
| License (documented) | CC-BY-SA-4.0 | `data/README.md` (Kaggle metadata) |

### Fresh / Rotten distribution (eligible)

- **Fresh:** 28,109  
- **Rotten:** 25,505  

Per-split freshness is approximately balanced (~52% Fresh in each split per `split_summary.json`).

### Class imbalance (eligible counts)

| Tier | Examples (count) |
|------|------------------|
| Largest | Pomegranate 7,527; Apple 7,731; Banana 7,118 |
| Smallest | Watermelon 201; Jujube 400; Papaya 543 |

Max/min ratio ≈ **38:1** (Apple vs Watermelon).

### Quality & leakage (documented)

| Finding | Count | Source |
|---------|------:|--------|
| Cross-class exact SHA-256 duplicates | 2 groups / 4 images | Excluded at Gate 3 |
| pHash collision groups | 4,164 | Audit |
| Shared basenames across folders | 1,864 basenames | Leakage analysis |
| Problematic image log | 3 rows (1 CMYK, 2 dup paths) | `problematic_images.csv` |

**Recommendation (existing Phase 11):** Group-aware splits by `group_id` / hash; pHash overlap remains a **known risk** for V2 if external images added without dedup.

### Train/validation/test structure

- Manifest columns include `image_path`, `sha256`, `group_id`, produce/freshness labels, `split`, `sample_status`.
- **Not rescanned** in 16A; counts taken from committed artifacts only.

---

## Step C — Model, checkpoints, pretrained weights

### Architecture (confirmed)

From `foodguard/models.py` and read-only checkpoint inspect:

| Component | V1 EfficientNet-B0 |
|-----------|------------------|
| Backbone | `torchvision.models.efficientnet_b0` |
| Feature dimension | **1,280** (`classifier[1].in_features`) |
| Backbone output | Global pooled vector (classifier replaced with `Identity`) |
| Produce head | `Dropout → Linear(1280, 21)` |
| Freshness head | `Dropout → Linear(1280, 2)` |
| Wrapper | `MultiTaskClassifier` |

V1 checkpoint metadata (`outputs/experiments/efficientnet_b0/best.pt`, read-only): format **2**, epoch **16**, `num_produce` **21**, `num_freshness` **2**, ImageNet norm in payload.

### Pretrained ImageNet weights

| Check | Result |
|-------|--------|
| Local cache file | **Present:** `~/.cache/torch/hub/checkpoints/efficientnet_b0_rwightman-7f5810bc.pth` (~21.4 MB) |
| URL (torchvision) | `https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth` |
| Reuse without download | **Yes on this machine** — torchvision loads from cache when `pretrained=True` |

**Not modified:** V1 `best.pt` (no load/save of altered state).

### Feature extraction utilities

| Item | Status |
|------|--------|
| `foodguard/` embedding module | **None found** |
| Feasible approach | `model.backbone(images)` or forward hook before heads |
| V1 checkpoint for features | Load checkpoint, use backbone weights only (read-only forward in future phase) |

### Comparison for V2 experiments (recommendation)

| Source | Pros | Cons |
|--------|------|------|
| **A. ImageNet pretrained B0** | General vision features; no produce bias; standard baseline | Not tuned to produce/freshness photography |
| **B. V1 FoodGuard B0 checkpoint** | Domain-aligned to Freshness44 lighting/rot/decay | Biased toward **21** classes; head not usable for 50-way without retrain |
| **C. Both** | Ablation: domain transfer vs from-scratch fine-tune | Two embedding caches if both used — version metadata required |

**Domain bias note:** V1 embeddings emphasize Freshness44’s visual distribution (smartphone market photos, specific 21 categories). They may **under-represent** new tropical/international classes and OOD backgrounds until fine-tuned or mixed with external data.

---

## Step D–G pointers

Detailed proposals:

- [`phase16a_data_strategy.md`](phase16a_data_strategy.md)
- [`phase16a_proposed_50_class_taxonomy.csv`](phase16a_proposed_50_class_taxonomy.csv)
- [`phase16a_open_set_data_requirements.md`](phase16a_open_set_data_requirements.md)
- [`phase16a_storage_compute_estimates.md`](phase16a_storage_compute_estimates.md)

---

## V1 preservation statement

No changes to V1 checkpoints, manifests, label mapping, Streamlit app, training results, or datasets in Phase 16A.

---

## Unresolved questions (for Gate V2)

1. Which external datasets provide **Fresh/Rotten** labels for new 29 classes?
2. Final assignment of V1 classes to tropical vs international (several are grown globally).
3. OOD produce list and legal/redistribution constraints for external images.
4. Whether V2 trains from ImageNet backbone only or stages from V1 backbone weights.
5. Embedding schema versioning and whether to retain a minimal reference image archive.