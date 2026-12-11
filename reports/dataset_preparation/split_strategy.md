# Split Strategy Design — Freshness44 (not executed)

## Targets (Gate 3)

| Split | Ratio | Seed |
|-------|------:|------|
| Train | 70% | 42 |
| Validation | 15% | 42 |
| Test | 15% | 42 |

**Unit of assignment:** SHA-256 group (one path per hash among eligible images).  
**Eligible images:** 53,612 (see [`exclusion_policy.md`](exclusion_policy.md)).

`GroupShuffleSplit` alone is **insufficient** because it does not preserve label proportions. Use a **stratified group** procedure.

---

## Recommended method: iterative stratified group assignment

**Input:** List of groups `g` with metadata:

- `size` = number of images in group (usually 1)
- `produce` = canonical produce label (single value per group; if multiple, split group at SHA level first)
- `freshness` = Fresh | Rotten

**Goal:** Assign each group to train | val | test minimizing deviation from:

1. Overall 70/15/15 **image counts**
2. Marginal produce distribution (21 classes)
3. Marginal freshness distribution
4. Joint `(produce, freshness)` distribution (44 cells after merge, minus empty none expected)

### Algorithm sketch

1. Load eligible images + labels from folder mapping + exclusions.  
2. Compute `sha256` per image; build groups.  
3. Shuffle groups with `random.Random(42)`.  
4. **Greedy assignment:** sort groups descending by `size` (large groups first). For each group, place it in the split that minimizes a composite cost:

   ```text
   cost = w1 * |n_split/n_total - target_split| 
        + w2 * L1(produce_hist_split, produce_hist_target)
        + w3 * L1(freshness_hist_split, freshness_hist_target)
        + w4 * L1(joint_hist_split, joint_hist_target)
   ```

   Default weights: `w1=1, w2=2, w3=1, w4=2` (tune in Phase 11 if needed).

5. **Rare cells:** `(Watermelon, Fresh)` has 51 images — expect ±1–2 images per split after rounding. Document in split report; do not merge classes.

### Expected rounding

On 53,612 images:

| Split | Target count |
|-------|-------------:|
| Train | 37,528 |
| Val | 8,042 |
| Test | 8,042 |

Deviations of a few images per split are acceptable if group integrity is preserved.

---

## Alternatives considered

| Method | Issue |
|--------|--------|
| `GroupShuffleSplit` | No stratification on produce/freshness |
| Per-class folder shuffle 70/15/15 | Breaks SHA groups; leaks exact duplicates if any remain |
| Random image shuffle | Same leakage risk |
| sklearn `StratifiedGroupKFold` (single holdout) | One val fold only; need three-way partition → use custom greedy or multilabel stratified group tools |

---

## Leakage validation (post-split)

1. Assert disjoint paths across splits.  
2. Assert no SHA-256 in multiple splits.  
3. Assert 4 excluded paths absent.  
4. Log max |actual_ratio - target_ratio| per produce and per freshness.  
5. **Test lock:** `test` paths hashed and stored; no hyperparameter tuning may read test labels except final `foodguard.evaluate`.

---

## Reproducibility

- Persist: seed, algorithm version, `label_mapping.json` hash, audit JSON SHA-256, exclusion CSV hash.  
- Output location (Phase 11 only): `data/splits/freshness44_manifest.json` (not created yet).

---

## Rare-class notes

| Produce | Eligible | Risk |
|---------|----------:|------|
| Watermelon | 201 | Smallest produce; test F1 high variance |
| Pear | 604 | Small; large phash homogeneity within Fresh |
| Papaya | 543 | Small |

Macro F1 (produce) will reflect these tails; report per-class tables per [`EVALUATION_PROTOCOL.md`](../../docs/EVALUATION_PROTOCOL.md).