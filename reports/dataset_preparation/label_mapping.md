# Freshness44 — Canonical Label Mapping (Gate 3)

**Status:** Approved for Phase 11 split generation.  
**Machine-readable:** [`label_mapping.json`](label_mapping.json)  
**Dataset root:** `data/raw/freshness44/Freshness44/`

## Summary

| Item | Value |
|------|------:|
| Original class folders | 44 |
| Canonical produce classes | 21 |
| Freshness classes | 2 (`Fresh`, `Rotten`) |
| Total images (raw) | 53,616 |
| Excluded (cross-class exact dupes) | 4 |
| **Eligible images** | **53,612** |

Labels are derived **only** from folder names (`{Produce}_{Freshness}/`). No visual inference.

## Produce index order

Indices are **stable ASCII ascending** on canonical produce name (Gate 3 merge applied before sorting):

| Index | Produce | Eligible images (Fresh + Rotten) |
|------:|---------|----------------------------------:|
| 0 | Apple | 7,731 |
| 1 | Banana | 7,118 |
| 2 | Bellpepper | 3,742 |
| 3 | Bitter_Gourd | 684 |
| 4 | Carrot | 1,110 |
| 5 | Cucumber | 1,525 |
| 6 | Grape | 915 |
| 7 | Guava | 2,681 |
| 8 | Jujube | 400 |
| 9 | Kaki | 885 |
| 10 | Lime | 2,179 |
| 11 | Mango | 982 |
| 12 | Orange | 6,607 |
| 13 | Papaya | 543 |
| 14 | Peach | 1,009 |
| 15 | Pear | 604 |
| 16 | Pomegranate | 7,527 |
| 17 | Potato | 1,164 |
| 18 | Strawberry | 1,598 |
| 19 | Tomato | 4,409 |
| 20 | Watermelon | 201 |

**Grape merge:** `Grape_*` (515) + `Grapes_*` (400) → canonical **Grape** (915).

## Freshness index order

| Index | Label |
|------:|-------|
| 0 | Fresh |
| 1 | Rotten |

Eligible totals: Fresh **28,109**; Rotten **25,505** (two Fresh carrot images excluded).

## Folder → label rules

1. Parse folder name with rightmost `_` separator: `{produce_part}_{Fresh|Rotten}`.
2. Map `produce_part` to canonical produce (`Grapes` → `Grape`; all others unchanged).
3. Freshness is the suffix token (`Fresh` or `Rotten`).
4. Skip paths listed in [`excluded_samples.csv`](excluded_samples.csv).

Multi-task labels per eligible image: `(produce_index, freshness_index)`.

## Model head sizes

- **Produce classification head:** 21 logits  
- **Freshness classification head:** 2 logits  

## Code alignment (not implemented in this phase)

`foodguard.config.FRUIT_CLASSES` still holds eight prototype lowercase fruit names. Phase 11+ should load produce and freshness vocabularies from `label_mapping.json` (or a derived manifest) and rename user-facing metrics to **Produce**, not Fruit. See [`final_experiment_config.md`](final_experiment_config.md).

## Regeneration

```bash
.venv/bin/python scripts/plan_freshness44_preparation.py
```