# Phase 16B — Acquisition architecture

**Date:** 2026-12-11  
**Status:** Design only. The collector is not implemented and no download is authorized.

This plan prepares a later collector for about 50,000 usable produce images, plus separate OOD pools. Usable means the image decodes, passes the quality rules, is not a duplicate, has a checked license, and has a reviewed class label.

---

## 1. What is frozen

Do not write, rename, or delete any of these:

| Asset | Path |
| --- | --- |
| V1 images | `data/raw/freshness44/` |
| V1 manifests and label maps | existing `reports/dataset_preparation/` files |
| V1 checkpoints | `outputs/experiments/` |
| V1 app | `app/streamlit_app.py` and related V1 code |
| Phase 16A reports | `reports/v2/phase16a_*` |

New files belong under `data/v2/` and `reports/v2/`. Create those directories only in the implementation phase.

---

## 2. Directory layout

| Path | Role | Lifetime |
| --- | --- | --- |
| `data/v2/tmp/incoming/` | Partial and completed downloads | Delete only after validation and both embedding jobs succeed |
| `data/v2/tmp/rejected/` | Corrupt or refused files, with a reason log | Keep the log. Delete rejected pixels after review. |
| `data/v2/reference/` | Small legal reference subset | Keep |
| `data/v2/manifests/` | Source, license, hash, and split tables | Keep |
| `data/v2/embeddings/` | Float16 feature files | Keep |

V1 images are registered in the manifest by their current path. They are not copied into `incoming/`.

---

## 3. Collector

One adapter per source. A shared driver calls the adapter. Adapters do not invent labels.

| Adapter | Access | Stop rule |
| --- | --- | --- |
| `local_freshness44` | Read the existing eligible manifest | Never download |
| `fruits360` | Git clone or Kaggle API | Skip until a higher-resolution release is verified, or tag every 100×100 file as below the quality gate |
| `open_images` | Official Open Images tools, one label at a time | Drop an image if its own license cannot be recorded |
| `coco_ood` | Official COCO 2017 download | Keep non-produce boxes only, and only with a recorded image license |
| `huggingface` | `datasets` download for a named, license-cleared repo | Refuse CC BY-NC-ND and any missing license |
| `commons` | MediaWiki API metadata, then the file URL | Refuse a file until the license name is stored |
| `kaggle_single` | Kaggle API for one approved dataset | Require the dataset id and license in the job config |

### Transfer rules

- Retry network errors with backoff. Do not retry a license refusal.
- Honor rate limits and `Retry-After`.
- Save a `.partial` file and resume by byte range when the server allows it.
- Write a sidecar JSON before the image is accepted: source URL or dataset id, retrieval time, adapter version, HTTP status, and license name.
- Store Kaggle credentials only in `~/.kaggle/kaggle.json`, which is already gitignored.

---

## 4. Acceptance checks

Run these in order. A failure removes the file from the usable pool.

1. **License.** The source license is on an allow-list for this project: CC BY 4.0, CC BY-SA 4.0, or CC0, plus the already stored Freshness44 CC BY-SA 4.0 files. Missing, NC, or ND licenses stop that file.
2. **Decode.** The file opens as an image. Truncated files go to OOD-C only when they are not also used as unknown produce.
3. **Class.** The folder or label maps to one canonical name in `phase16b_approved_taxonomy.csv`. `Dates` does not map to Jujube. `Maracuja` does not map to Passion Fruit without a review flag.
4. **Resolution.** The shorter side must be at least 224 pixels. Fruits-360 100×100 fails this gate.
5. **Exact duplicate.** SHA-256 matches an earlier accepted file. Keep one record and link the duplicate.
6. **Near duplicate.** pHash within the existing V1 threshold stays in the same split. Do not count it as a new usable image.
7. **OOD leak.** A known-class image cannot enter OOD-A or OOD-B.

Logs include the source id, class, reason code, and file hash. They do not include credentials.

---

## 5. Reference subset

After a file passes the checks, keep a reference copy when the license allows redistribution.

| Rule | Value |
| --- | --- |
| Count | Up to 20 accepted images per class |
| Selection | Spread across sources. Do not take 20 rotation frames of one fruit. |
| Location | `data/v2/reference/<class>/` |
| Manifest columns | sha256, canonical class, source id, license, author or dataset citation, original URL |

The full temporary download can be deleted only after:

- the usable manifest is written,
- both embedding files for that manifest exist,
- a sample of reference images opens correctly,
- a person confirms the cleanup report.

Until that sign-off, `data/v2/tmp/` stays.

---

## 6. Embedding plan

Do not run extraction in Phase 16B.

| Extractor id | Weights | Output |
| --- | --- | --- |
| `imagenet_efficientnet_b0` | torchvision ImageNet EfficientNet-B0, already cached locally | 1,280 float16 values |
| `foodguard_v1_efficientnet_b0` | backbone only from `outputs/experiments/efficientnet_b0/best.pt` | 1,280 float16 values |

Both use the V1 preprocessing: letterbox to 224 and ImageNet normalization. The manifest stores:

- `extractor_id`
- `preprocess_hash` of the preprocessing code and settings
- `weights_sha256` when the file is local
- source image `sha256`

The job is resumable. An image whose pair of vectors is already stored is skipped. The two extractors stay in separate files so an experiment can compare them. V1 checkpoint bytes are read and not rewritten.

Storage is small relative to the images: 50,000 images × 1,280 dimensions × 2 bytes × 2 extractors is about 256 MB, plus the index. That is an estimate from the dimensions, not a measured file.

---

## 7. Suggested job order

1. Register the local Freshness44 eligible rows. Do not copy the image bytes.
2. Add only license-cleared external classes that are still under 1,000 usable images.
3. Build OOD-B from COCO after the license filter.
4. Build OOD-A only from the held-out species list.
5. Build OOD-C from rejected and donated files.
6. Extract embeddings.
7. Review the reference subset.
8. Only then delete temporary pixels that the license does not require keeping.

---

## 8. Non-goals

- No training.
- No Streamlit change.
- No package install in this phase.
- No Google Images scraper.
- No automatic start of Phase 17.
