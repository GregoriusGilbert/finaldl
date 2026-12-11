# Phase 17B — Pilot acquisition

**Date:** 2026-12-11  
**Cap:** 100 accepted images per class, 300 accepted images overall.  
**Manifest:** `data/v2/manifests/phase17b_pilot.jsonl`  
**Command:** `.venv/bin/python scripts/v2_phase17b_pilot.py`

The Phase 17A collector validated bytes, hashed them, wrote the manifest, and wrote job checkpoints. A local read-only adapter was added because Phase 17A had no adapter that could read an on-disk file. `ExternalSourceAdapter.fetch` still refuses a generic external call.

Accepted counts below are rows with `validation_status=accepted` and `eligible_for_target=true`.

| Class | Accepted | Other manifest rows | Cap |
| --- | ---: | ---: | ---: |
| Apple | 100 | 7 near-duplicate flags | 100 |
| Dragon Fruit | 100 | 7 exact duplicates, 1 near-duplicate flag | 100 |
| Jackfruit | 100 | 0 | 100 |
| Total | 300 | 15 | 300 |

No class has more than 100 accepted images. The manifest has 315 rows and 300 eligible rows. Rejected rows in the manifest: 0. Files below 224 pixels were not submitted and were not upscaled.

---

## 1. What was stored

| Path | Role |
| --- | --- |
| `data/v2/validated/` | 308 files: 300 accepted plus 8 flagged near-duplicates. Exact duplicates were not written again |
| `data/v2/raw/dragonfruit/` | 267 raw JPEG files taken from the parquet before the cap stopped the job |
| `data/v2/raw/jackfruit/` | 149 JPEG files taken from complete zip members |
| `data/v2/temporary/dragonfruit/raw-train.parquet` | Raw split, 2,127 rows, 315,920,809 bytes |
| `data/v2/temporary/jackfruit/` | Full official zip (2,510,124,202 bytes, 935 images). Not deleted |
| `data/v2/jobs/` | One checkpoint per class |
| `data/v2/metadata/phase17b_v1_baseline.json` | Hashes of 9 V1 files, taken before the first copy |

Apple bytes were read from `data/raw/freshness44/` and written only under `data/v2/`. The source files were not moved.

---

## 2. Apple

Eligible Freshness44 rows: 7,731 (Fresh 3,468, Rotten 4,263).  
Non-augmented files at or above 224 pixels: Fresh pool 1,927, Rotten pool 1,742.  
Augmented filenames skipped before the collector: 3,153.  
Below 224 pixels and not copied: 909 in that non-augmented pass. An earlier full header scan, including augmented names, found 1,244 files below 224.

The job received a spaced sample and stopped at 100 accepted images. It wrote 107 manifest rows: 100 accepted and 7 near-duplicate flags. Freshness on the accepted rows is `fresh` 54 and `rotten` 46. Every accepted file is a 256×256 JPEG. Larger Apple files exist locally, but the cap was reached before they were needed.

License on every accepted row: `CC-BY-SA-4.0`, source `freshness44`.

---

## 3. Dragon Fruit

The raw parquet has 2,127 images. The job kept every 8th image that decoded at 800×800, wrote 267 raw files, and stopped at 100 accepted images. All 100 are labeled `Immature Dragon Fruit` at the source. Mature images are in the parquet and were not reached before the cap. Freshness is null on all 100 rows. Do not read maturity as Fresh or Rotten.

Manifest rows: 100 accepted, 7 `duplicate_reference`, 1 `flagged_near_duplicate`. Every accepted file is an 800×800 JPEG. License: `CC-BY-4.0`.

---

## 4. Jackfruit

Complete JPEG members in the downloaded prefix were grouped to one frame per minute, then checked by the collector. 149 files were written under `data/v2/raw/jackfruit/`. The job accepted the first 100. There is no duplicate or rejection row for this class. Freshness is null. Sizes of accepted files run from 1,506 pixels on the shorter side to 4,000 on the longer side. All are JPEG. License: `CC-BY-4.0`.

The full zip was not required once the cap was reached.

---

## 5. Checks that were not bypassed

- Unknown licenses were not treated as allowed.
- SHA-256 duplicates were not accepted twice.
- Near-duplicates were flagged and were not counted toward 100.
- Nothing under 224×224 was resized to pass.
- No embedding file was written.
- No training command was run.
