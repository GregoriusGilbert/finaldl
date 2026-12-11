# Split Grouping Policy — Freshness44 (Phase 11 input)

Defines how to build **groups** so related images never cross train/val/test. **No groups or splits are materialized in Phase 10.**

## Group ID hierarchy

1. **Primary: `sha256` group**  
   - One group per file SHA-256 among eligible images.  
   - Singleton groups are allowed.  
   - Excluded paths are not assigned any group.

2. **Secondary (optional, conservative): phash review groups**  
   - Only for phash collision buckets where **all** paths share the same canonical `(produce, freshness)` and bucket size ≥ 10.  
   - Merge SHA-256 singletons into a **review group** keyed by `(produce, freshness, phash)` **only when** manual or scripted spot-check shows ≥2 paths with Hamming distance ≤ 5 (not implemented automatically in Phase 10).  
   - Default for Phase 11: **do not** auto-merge phash buckets; rely on SHA-256 groups only unless spot-check expands policy.

3. **Not used:** basename, folder name alone, or global phash=0 union across classes.

## Rationale

- Cross-class exact duplicates are **excluded**, not grouped.  
- Basename sharing is coincidental across classes.  
- Large phash buckets (e.g. 479× `Pear_Fresh`) are mostly distinct files with similar layout; forcing one group would over-constrain splits.

## Leakage validation checks (after split creation)

1. No SHA-256 appears in more than one split.  
2. Count excluded paths = 4; eligible assigned = 53,612.  
3. Report per-split `(produce, freshness)` counts vs targets (70/15/15).  
4. Optional: sample 50 phash buckets with size > 20 and verify split purity ≥ 95% for within-class buckets.

## Limitations

- Near-duplicates with different hashes or phash > 0 may still leak weakly; mitigation is conservative grouping + held-out test set touched once.  
- Augmented filenames (`translation_*`, etc.) are not parsed; SHA-256/phash handle some cases only.

## Implementation note

Phase 11 should assign each eligible image:

```text
group_id = sha256_hex
```

and pass `group_id` to a stratified group splitter (see [`split_strategy.md`](split_strategy.md)).