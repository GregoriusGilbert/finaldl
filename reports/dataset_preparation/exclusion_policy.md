# Exclusion Policy — Freshness44 (Gate 3)

## Purpose

Remove images that cannot support supervised multi-task learning without label contradiction, **without** deleting or moving raw files.

## Approved exclusions

### Cross-class exact duplicates (SHA-256)

The dataset audit found **2** SHA-256 groups (4 images) where the same file bytes appear under **different freshness labels** (Carrot Fresh vs Carrot Rotten).

**Policy:** Exclude **all four** paths from train/val/test manifests.

| Group ID | SHA-256 | Paths |
|----------|---------|-------|
| `exact_dup_cross_class_1` | `503d881f7cf8488e6681a51ea340ce70c0db15004ec023ebf6ba9846c0effc7a` | `Freshness44/Carrot_Fresh/freshCarrot (534).jpg`, `Freshness44/Carrot_Rotten/rottenCarrot (31).jpg` |
| `exact_dup_cross_class_2` | `9d5754372d08d38115fcf99fe1ef0ff945e6c02c0db86cc6cb10221fbbe92d6d` | `Freshness44/Carrot_Fresh/freshCarrot (536).jpg`, `Freshness44/Carrot_Rotten/rottenCarrot (527).jpg` |

Evidence: [`excluded_samples.csv`](excluded_samples.csv), audit [`problematic_images.csv`](../dataset_audit/problematic_images.csv).

## Not excluded in this phase

| Finding | Policy |
|---------|--------|
| CMYK carrot (`freshCarrot (545).jpg`) | Keep; convert at preprocessing (see [`preprocessing_strategy.md`](preprocessing_strategy.md)) |
| Other exact SHA-256 groups | Audit reports only the two cross-class groups above; after excluding all four members, no remaining multi-image SHA-256 groups are expected among eligible images |
| Shared basenames / phash collisions | Handled via **split grouping**, not exclusion (see [`grouping_policy.md`](grouping_policy.md)) |

## Manifest representation (Phase 11)

- Each split entry should carry `excluded: false` by default.
- Excluded paths may be omitted from manifests or listed in `excluded_samples.csv` and filtered at load time.
- Raw files under `data/raw/freshness44/` remain untouched.

## Count impact

- Original: 53,616  
- Excluded: 4  
- Eligible: **53,612**