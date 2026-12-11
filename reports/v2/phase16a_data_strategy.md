# Phase 16A — V2 Data Strategy Proposal

**Status:** Recommendation for review (not implemented).  
**Constraint:** Feature extraction **requires image pixels** at least temporarily; embeddings cannot be created without decoding images.

---

## Goals (V2)

- Expand **21 → 50** produce classes while keeping **Fresh / Rotten**.
- Add **open-set** detection (known vs unknown).
- Reduce **long-term storage** via embedding caches + selective image retention.
- Reuse **Freshness44 (V1)** without breaking V1 artifacts.

---

## Approach comparison

### A. Download → process → retain embeddings (+ discard bulk images)

| Dimension | Assessment |
|-----------|------------|
| Storage | **Low** long-term (embeddings + metadata); **high** transient during ingest |
| Network | **High** during download bursts |
| Processing time | **High** upfront extraction; **low** repeat training on embeddings |
| Reproducibility | **Medium** — if raw images deleted, must pin extractor weights + preprocessing version |
| Licensing | Must comply per source; attribution in metadata |
| Freshness labels | Only where datasets provide them (Freshness44 for 21 classes) |
| Image retention | Optional after embed; **risk** to auditing and relabeling |

### B. Stream / remote access → embed on the fly

| Dimension | Assessment |
|-----------|------------|
| Storage | **Lowest** local image storage |
| Network | **Continuous** dependency |
| Processing time | **Slower** per epoch if re-fetching; cache embeddings to amortize |
| Reproducibility | **Low–medium** unless URLs + versions snapshotted |
| Licensing | Hot-linking often **disallowed** — verify per provider |
| Freshness labels | Same as source |
| Image retention | Usually none locally |

### C. V1 Freshness44 + external sources (hybrid)

| Dimension | Assessment |
|-----------|------------|
| Storage | **Medium** — keep V1 images already on disk (~7.4 GiB uncompressed per `data/README.md`) |
| Network | **Targeted** for 29 new classes + OOD sets |
| Processing time | Incremental embed batches per source |
| Reproducibility | **High** for V1 portion; document external snapshot dates |
| Licensing | Freshness44 CC-BY-SA-4.0; external per dataset |
| Freshness labels | **Strong** for 21 classes; **weak** for many externals |
| Image retention | Keep V1; selective keep for externals |

### D. Pretrained vision models — zero-shot / embedding-only probes

| Dimension | Assessment |
|-----------|------------|
| Storage | Embeddings + text/class prototypes |
| Network | Model weights already cached; may need CLIP-like weights later |
| Processing time | Fast experiments; may not match fine-tuned 50-way accuracy |
| Reproducibility | Good if model + preprocess versioned |
| Licensing | Model-specific |
| Freshness labels | **Not provided** by zero-shot produce models — still need Freshness44 or labels |
| Image retention | Same pixel access requirement |

---

## Recommended hybrid (practical)

**Primary:** **C + A** — treat Freshness44 as frozen V1 corpus (already local); add external class-balanced downloads for **29 new classes** and OOD buckets; run **batch embedding extraction** with versioned preprocessing; store:

1. **Embedding store** (float16 recommended for scale) with keys: `sha256`, `source`, `produce_label`, `freshness_label` (nullable), `extractor_id`, `preprocess_hash`.
2. **Metadata catalog** (CSV/Parquet) with license, URL, attribution, capture date if known.
3. **Reference image subset** (~5–20 images per class where license permits) for human audit, confusion analysis, and Streamlit regression — **not** the full 100k archive unless required.
4. **Do not delete** V1 manifest-linked images on disk (V1 app and reproducibility).

**Secondary experiments:** **D** for OOD score calibration baselines; **B** only for sources with stable APIs and explicit license to cache.

### Freshness strategy for new classes

| Class set | Freshness signal |
|-----------|------------------|
| V1 21 classes | Freshness44 folder labels (confirmed) |
| New 29 classes | **Needs research** — likely separate freshness datasets or weak supervision; cannot assume Fresh/Rotten from ImageNet-style sets |
| OOD | **No** freshness label — used for open-set only |

### Deduplication

- **SHA-256** exact dedup across all sources (extend V1 policy).
- **pHash** near-dup flag for split assignment (lesson from V1: 4,164 groups).
- Exclude near-duplicates across **train vs OOD holdout**.

### Reproducibility safeguards

- Pin: `torchvision` EfficientNet-B0 weight URL/hash, `foodguard.preprocessing` parameters (224 letterbox, ImageNet norm).
- Record extractor variant: `imagenet_b0_v1` vs `foodguard_v1_b0_backbone`.
- Resumable jobs: manifest of processed `sha256` to skip completed embeddings.

### Image deletion policy (recommendation)

Deleting **all** source images after embedding saves disk but **impedes** relabeling, legal audit, and debugging misclassifications. Prefer:

- Retain V1 dataset in place.
- For externals: retain **metadata + small reference set**; full images optional after QA sign-off.

---

## Explicit non-claims

- Embeddings **cannot** be generated without reading image bytes at least once.
- Phase 16A **does not** download data or run extraction.

---

## Open decisions (user approval)

1. Target images per class for the 29 new classes (balance vs budget).
2. Whether freshness for new classes is in-scope for V2.0 or a later milestone.
3. Which OOD sources are academically acceptable for BINUS submission.