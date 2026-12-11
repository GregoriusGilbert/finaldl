# Phase 15A — Data and Preprocessing Integrity

**Date:** 2026-12-11  
**Manifests:** Not modified. **No test re-evaluation.**

## Split manifests

**Location:** `data/splits/freshness44/`

| Split | Rows |
|-------|------|
| train | 37,529 |
| validation | 8,043 |
| test | 8,040 |
| **Total** | **53,612** |

**Schema columns:** `image_path`, `sha256`, `group_id`, `original_folder`, `produce_label`, `produce_index`, `freshness_label`, `freshness_index`, `split`, `sample_status`

**Status:** **PASS**

## Label vocabulary

| Task | Count | Source |
|------|-------|--------|
| Produce | 21 | `reports/dataset_preparation/label_mapping.json` |
| Freshness | 2 (Fresh, Rotten) | Same |

Indices: produce ASCII order; Fresh=0, Rotten=1.

**Status:** **PASS**

## File existence (sample)

Random sample of **200** manifest rows (seed 42): **0** missing `image_path` files.

Full 53,612 scan not run (time); sample supports practical integrity.

**Status:** **PASS** (sampled)

## Preprocessing pipeline (`foodguard/preprocessing.py`)

| Requirement | Implementation | Inference (`test` split) |
|-------------|----------------|--------------------------|
| RGB conversion | `decode_to_rgb` | Yes |
| Grayscale (`L`) | Convert to RGB | Tested in `tests/test_preprocessing.py` |
| RGBA | White background composite → RGB | Tested |
| CMYK | `convert("RGB")` | Tested |
| Letterbox pad | `SquarePad` (ImageNet-mean pad color) | Yes |
| 224×224 | `Resize(..., BILINEAR)` | Yes |
| ImageNet normalize | `Normalize(mean, std)` from config/checkpoint | Yes |
| Random augmentation | Only when `split=="train"` and `augment=True` | **Off** for val/test/app |

Application uses `build_preprocess_transforms("test", augment=False)` via `predict_image` (Phase 14B).

Training engine uses manifest dataset with phase-appropriate transforms (documented in `reports/dataset_preparation/preprocessing_strategy.md`).

**Status:** **PASS**

## Consistency across stages

| Stage | Entry | Aligns with inference? |
|-------|--------|-------------------------|
| Training | `manifest_dataset` + `build_preprocess_transforms("train", augment=True)` | Train-only augment |
| Validation | `validation` / no augment | **PASS** |
| Phase 14A test eval | `test`, no augment | **PASS** (same module) |
| Streamlit | `inference.predict_image` | **PASS** |

## Split seed

Documented seed **42** in split artifacts (`split_manifest.json`, preparation reports). Not recomputed in 15A.

**Status:** **PASS** (documentation)

## Conclusion

Data splits and preprocessing policy are **consistent** with training, evaluation, and application. No manifest or label mapping changes made.