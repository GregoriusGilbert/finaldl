# Data Leakage Analysis — Freshness44

**Sources:** [`freshness44_audit.json`](../dataset_audit/freshness44_audit.json), probe [`_leakage_probe.json`](_leakage_probe.json) from `scripts/plan_freshness44_preparation.py` (2026-12-07).

Eligible pool for splits: **53,612** images (four cross-class exact duplicates excluded).

---

## A. SHA-256 exact duplicates

| Metric | Value |
|--------|------:|
| Audit multi-image SHA-256 groups | 2 |
| Images in those groups | 4 |
| Cross-class label conflict | Yes (Carrot Fresh ↔ Rotten) |

**Finding:** All exact duplicate groups are the approved cross-class conflicts. No within-class byte-identical pairs were reported.

**After Gate 3 exclusion:** Expected **zero** remaining multi-image SHA-256 groups among eligible paths (all duplicate members removed).

**Split implication:** Future splits must still assign by hash group as a safety invariant, but no additional exact-hash groups remain beyond the excluded set.

---

## B. Shared basenames

| Metric | Value |
|--------|------:|
| Distinct basenames appearing in >1 path | 1,864 |
| Total paths in those groups | 6,847 |
| Basenames with `(n)` numbering pattern | 17 |

### Interpretation (sampled)

Top shared names are generic (`image3.jpg`, `image11.jpg`, …) reused **across many produce/freshness folders** (e.g. 14–15 folders per basename).

For representative groups (up to 12 paths hashed per group):

- **SHA-256 values differ** across folders (e.g. `image11.jpg`: 12 unique hashes in first 12 paths).
- **No sampled cross-folder basename group showed identical SHA-256** across all capped paths.

**Conclusion:** Shared basenames reflect **coincidental naming** (dataset collection templates), not reliable duplicate detection. **Do not** group splits by basename alone.

**Residual risk:** A rare basename collision with identical bytes across classes would not be caught by basename logic; SHA-256 grouping covers exact cases (already handled).

---

## C. Perceptual hash (pHash) clusters

| Parameter | Value |
|-----------|-------|
| Library | `imagehash.phash` (default: 8×8 DCT, hash size 8 → 64-bit) |
| Collision definition | Identical phash string (Hamming distance 0) |
| Collision groups | 4,164 |
| Median group size | 2 |
| Largest group | 479 |

### Representative buckets (re-measured)

| Size | Folder concentration | SHA-256 in sample | Interpretation |
|------|----------------------|-------------------|----------------|
| 2 | `Apple_Rotten` (2) | 2 unique | Similar-looking rotten apples; **not** byte duplicates |
| 10 | `Tomato_Rotten` (10) | 10 unique | Template-like tomato photos; visually similar, distinct files |
| 479 | `Pear_Fresh` (479) | 20/20 unique in cap | **Homogeneous class + repeated imaging setup** (icons/thumbnails); high phash collision rate, low near-duplicate certainty at Hamming 0 |

**False-positive risk:** Using phash collisions alone would over-merge unrelated images (especially in `Pear_Fresh`). **Hamming threshold > 0** without manual review is unsafe at dataset scale.

**False-negative risk:** True augmented copies with larger visual drift may sit outside phash=0 buckets.

---

## Summary

| Signal | Leakage severity | Recommended use |
|--------|------------------|-----------------|
| SHA-256 (eligible set) | Low after exclusions | Mandatory group constraint |
| Shared basename | Low for exact leakage | Informational only |
| phash = 0 collisions | Medium (structural similarity) | Optional **within-class** conservative grouping for large buckets only |

Detailed split grouping rules: [`grouping_policy.md`](grouping_policy.md).