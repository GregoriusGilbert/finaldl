# Phase 16A — Open-Set Data Requirements (V2 Proposal)

**Status:** Planning only — no data collected in 16A.

---

## Objective

Detect inputs that are **not** among the **50 known produce classes**, without treating **Fresh/Rotten** or **quality reject** as open-set produce categories.

---

## Data categories

| Category | Description | Freshness label? | Used as |
|----------|-------------|------------------|---------|
| **K1 — Known 50 produce** | Supported taxonomy (includes all V1 21) | Yes when available (V1: yes) | Closed-set training / evaluation |
| **K2 — Unseen produce** | Real fruits/vegetables **not** in the 50 list | Optional; not for OOD score training | OOD **test** and threshold calibration |
| **K3 — Non-produce objects** | Kitchen items, hands, packaging, utensils, empty plate | No | OOD test + hard negatives |
| **K4 — Ambiguous / low-quality** | Blur, extreme crop, non-photo graphics | No | **Quality gate** (reject UX), not mixed into K1 labels |

**Rules:**

- Do **not** merge K2–K4 into the 50-way softmax training set.
- **Fresh/Rotten** remains a **binary task on K1** (and V1 subset), not an OOD class.
- Reserve **specific produce types** for K2 holdout (e.g. classes deliberately excluded from the 50) so OOD tests are not trivial variants of training classes.

---

## Split design (proposed)

### Training (closed world)

- **K1 only** for produce classifier (50-way).
- Freshness head trained on K1 samples with reliable Fresh/Rotten labels (primarily Freshness44 for V1 classes).

### Validation — dual use

| Val subset | Purpose |
|------------|---------|
| K1 val (standard) | Produce + freshness metrics |
| K2/K3 val (open-set pool) | Tune OOD threshold, temperature, energy score, or detector head |

Keep **group/hash disjointness** between K1 train and OOD val (extend V1 `group_id` policy).

### Test (final reporting)

| Test subset | Metric |
|-------------|--------|
| K1 test | Closed-set accuracy / F1 (produce + freshness) |
| K2 holdout produce | OOD detection rate (TNR on known rejection) |
| K3 non-produce | False acceptance rate |
| K4 quality | Rejection precision (separate from OOD produce) |

**Reserve rule:** Sample OOD produce classes **never appear in K1** at any split. Use **different images**, not just different crops of training classes.

---

## Separation: OOD vs quality rejection

| Signal | Mechanism (future) | Data |
|--------|-------------------|------|
| **Not a supported produce type** | Open-set score on embedding (e.g. max softmax, energy, Mahalanobis distance) | K2, K3 |
| **Bad upload** | Existing `foodguard.validate.inspect_image` + optional blur/exposure heuristics | K4 |

Streamlit UX (future): quality fail → user message “cannot analyze”; OOD → “unknown produce” without forcing a 50-way label.

---

## Suggested OOD content examples (research phase)

| Bucket | Examples (illustrative, not downloaded) |
|--------|----------------------------------------|
| Unseen produce | Classes considered for V2 but **excluded** from final 50 (e.g. corn, eggplant variants if not in list — **use holdout list from taxonomy review**) |
| Non-produce | Bottles, knives, cutting boards, packaged snacks |
| Ambiguous | Heavily JPEG-corrupted, <32 px crops, non-food clipart |

**Counts:** Not specified in 16A — recommend **≥500–2,000** images per OOD bucket for stable threshold tuning (estimate for planning).

---

## Leakage controls (from V1 lessons)

- SHA-256 dedup across K1 and OOD pools.
- pHash cluster: do not place same cluster in K1 train and OOD test.
- Shared basenames across folders were common in Freshness44 — apply to external scrapes.

---

## Freshness44-specific note

V1 dataset has **no** explicit non-produce or unknown-produce folders. **K2/K3/K4 require new data sources** — confirmed gap.

---

## Approval needed

1. Final list of **held-out produce species** for K2.
2. Whether OOD metric is **produce-only** or **produce-or-non-food** combined score.
3. Academic use of web-scraped negatives vs curated datasets.