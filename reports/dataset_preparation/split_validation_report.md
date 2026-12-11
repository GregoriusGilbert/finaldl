# Freshness44 Split Validation Report

**Phase:** 11 — leakage-safe manifests  
**Created (UTC):** see `data/splits/freshness44/split_manifest.json` → `created_at_utc`  
**Validation status:** **PASS** (SHA-256 constraints and manifest invariants; see pHash limitations below)

## 1. Dataset overview

| Item | Value |
|------|------:|
| Source | `data/raw/freshness44/Freshness44/` |
| Original images | 53,616 |
| Excluded (cross-class exact duplicates) | 4 |
| **Eligible / manifest rows** | **53,612** |
| Produce classes | 21 (Grape + Grapes merged) |
| Freshness classes | Fresh, Rotten |
| Joint label cells | 42 |

References: [`label_mapping.json`](label_mapping.json), [`excluded_samples.csv`](excluded_samples.csv), [`freshness44_audit.json`](../dataset_audit/freshness44_audit.json).

## 2. Split methodology

- **Groups:** `group_id` = SHA-256 of file bytes (singleton groups after exclusions).
- **Assignment:** Greedy stratified group placement, seed **42**, targets **70% / 15% / 15%**.
- **Cost:** Weighted deviation from target split sizes, produce marginals, freshness marginals, and joint `(produce, freshness)` marginals (`total=1`, `produce=2`, `freshness=1`, `joint=2`).
- **Tie-break:** Lower cost wins; ties prefer `train` → `validation` → `test`.
- **Basename / pHash:** Not used as hard grouping constraints (per [`grouping_policy.md`](grouping_policy.md)).

Implementation: `foodguard/freshness44_splits.py`, `scripts/create_freshness44_splits.py`.

## 3. Actual split counts

| Split | Count | % | Target | Δ from target |
|-------|------:|--:|-------:|--------------:|
| Train | 37,529 | 70.00% | 37,528 | +1 |
| Validation | 8,043 | 15.00% | 8,042 | +1 |
| Test | 8,040 | 15.00% | 8,042 | −2 |
| **Total** | **53,612** | 100% | 53,612 | 0 |

Group integrity prevented exact integer targets; deviations ≤2 images per split.

## 4. Class distribution quality

- All **21** produce classes appear in the combined manifest and in **each** split (minimum per-split produce count: Watermelon test **29**).
- Fresh and Rotten both represented in each split (train Fresh 19,677 / Rotten 17,852, etc.).
- Per-split tables: `data/splits/freshness44/split_summary.json` → `produce_per_split`, `freshness_per_split`.

## 5. Joint label distribution

42 `(produce, freshness)` cells populated globally. Smallest global cells (eligible):

| Produce | Freshness | Count |
|---------|-----------|------:|
| Watermelon | Fresh | 51 |
| Papaya | Fresh | 130 |
| Bitter_Gourd | Fresh | 327 |

Per-split joint histograms: `split_summary.json` → `joint_per_split`. No joint cell is empty in the full dataset; rare cells have low counts in val/test (stratification limitation).

## 6. Leakage validation — SHA-256

| Check | Result |
|-------|--------|
| Total manifest rows | 53,612 |
| Unique `image_path` | 53,612 |
| Excluded paths in splits | **0** |
| SHA-256 groups spanning >1 split | **0** |
| New multi-image SHA-256 groups at split time | **0** (would abort) |

## 7. pHash cross-split findings

Computed with `imagehash.phash` (identical hash = Hamming 0). **Not** used for grouping.

| Metric | Value |
|--------|------:|
| Identical-pHash buckets touching multiple splits | **2,310** |
| Largest bucket (Pear_Fresh, phash `b133ce6799cc6498`) | 479 images across train/val/test |

Interpretation: Visually similar templates within a class were split across partitions. This is **expected** under SHA-only grouping and matches Phase 10 risk analysis. **Does not fail** SHA validation; document as residual near-duplicate leakage risk.

Sample Hamming ≤5 cross-split pairs were measured on a subsample (see `create_freshness44_splits.py` JSON output / log).

## 8. Reproducibility

- Second in-memory assignment on copied records (no re-hash): **identical** `image_path` → split mapping.
- Re-run `scripts/create_freshness44_splits.py` with same code/config: assignments should match; only `created_at_utc` metadata may differ.

## 9. Limitations and risks

1. **pHash / near-duplicate leakage** across splits remains possible.  
2. **Rare classes** (Watermelon, Papaya) have high variance in val/test metrics.  
3. **Greedy** assignment is not globally optimal for stratification.  
4. Manifests reference raw paths only; no copied images.

## 10. Final split status

**PASS** for Phase 11 acceptance criteria: manifests complete, invariants verified, SHA-256 isolation enforced, exclusions honored, reproducibility confirmed.

**Not performed:** training, augmentation, Streamlit or model changes.