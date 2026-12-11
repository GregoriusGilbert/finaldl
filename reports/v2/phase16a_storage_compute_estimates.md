# Phase 16A — Storage & Compute Estimates (V2)

**Status:** Analytical estimates only — no benchmarking or embedding jobs run.

---

## Embedding assumptions

| Parameter | Value | Basis |
|-----------|-------|--------|
| Model | EfficientNet-B0 backbone | `foodguard/models.py` |
| Vector dimension | **1,280** | torchvision `efficientnet_b0` classifier `in_features` |
| Estimates below | Raw embedding bytes only | Excludes metadata, indexes, checkpoints, temp images |

### Per-vector storage

| Dtype | Bytes per dimension | **Per image** |
|-------|--------------------:|--------------:|
| float32 | 4 | 1,280 × 4 = **5,120 B (~5.0 KiB)** |
| float16 | 2 | 1,280 × 2 = **2,560 B (~2.5 KiB)** |

### Corpus totals (embeddings only)

| Images | float32 | float16 |
|-------:|--------:|--------:|
| 25,000 | ~122.1 MiB | ~61.0 MiB |
| 50,000 | ~244.1 MiB | ~122.1 MiB |
| 100,000 | ~488.3 MiB | ~244.1 MiB |

*Calculation: `N × 1280 × sizeof(dtype)`.*

### Metadata overhead (rough planning factor)

| Component | Order of magnitude (estimate) |
|-----------|----------------------------|
| CSV row per image (paths, labels, license) | ~200–500 B/image → 20–50 MiB @ 100k |
| Parquet + index | Similar to float16 embeddings or smaller with compression |
| Duplicate hash index | ~1–5% of embedding store |

**Recommendation:** Store **float16** embeddings for training prototypes; keep float32 optional for numerical studies.

---

## Transient image storage (not optional for first pass)

| Stage | Estimate | Note |
|-------|----------|------|
| V1 Freshness44 on disk | ~7.38 GiB images (documented) | Already present |
| External ingest buffer | Source-dependent | Plan peak disk ≥ largest batch download |
| Decode workspace | Batch size × ~1–3 MiB/decode peak | Freed after embed |

Embeddings **do not replace** the need for pixels during extraction.

---

## GPU / VRAM (read-only environment note)

**Observed on audit machine (2026-12-11, no workload started):**

| Item | Value |
|------|-------|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| VRAM | ~8 GB |
| RAM | ~32 GB |

**Implication (estimate):** Batch embedding with EfficientNet-B0 at 224×224 typically fits comfortably at batch 32–64 on 8 GB VRAM for inference-only (`torch.inference_mode()`). Exact max batch **not benchmarked** in 16A.

---

## Recommended processing patterns

| Practice | Rationale |
|----------|-----------|
| **Batch extraction** | Amortize GPU kernel launch; deterministic preprocessing |
| **Embedding cache** | Re-train 50-way head / OOD detector without re-reading all JPEGs |
| **Incremental processing** | Append-only manifest; skip `sha256` already in cache |
| **Hash-based deduplication** | Extend V1 SHA-256 + pHash policy |
| **Versioned preprocessing metadata** | `preprocess_hash`, `extractor_id`, `torchvision` version in sidecar JSON |
| **Resumable collector jobs** | Checkpoint cursor + failed-path retry log |

### Dual extractor experiments

If both **ImageNet B0** and **V1 backbone** embeddings are stored:

- ~**2×** embedding storage for the same image count (different `extractor_id`).
- Compare quality before dropping one.

---

## What was not done

- No full-dataset forward pass timing.
- No package installs or model downloads in 16A.
- V1 checkpoints unchanged.

---

## Summary

For **100k** images, raw float16 embeddings ≈ **244 MiB** — modest compared to retaining **100k JPEGs** (often tens of GiB). The cost shifts to **rigorous metadata, licensing, and a reference image policy** rather than embedding bytes alone.