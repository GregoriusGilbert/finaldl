# Phase 17A — Collector architecture

**Date:** 2026-12-11  
**Status:** Infrastructure only. No external download is authorized.

This package can register a source, check a license, validate an image, detect duplicates, write a versioned manifest, checkpoint a job, and report progress toward 1,000 images per class. It does not download, scrape, or train.

---

## 1. Where the code lives

New code is in `foodguard/v2/collector/`. V1 modules are unchanged.

| Module | Role |
| --- | --- |
| `config.py` | Schema version, 224-pixel minimum, retry defaults, protected paths |
| `models.py` | Source, image, sample, and job records |
| `registry.py` | License and eligibility checks |
| `adapters/base.py` | Adapter contract |
| `adapters/synthetic.py` | In-memory adapter for tests |
| `adapters/external.py` | Metadata placeholder. `fetch` always refuses |
| `validation.py` | Decode and size checks. No upscale |
| `deduplication.py` | SHA-256 and a 64-bit DCT perceptual hash |
| `manifest.py` | JSONL records and the 50-class label rules |
| `jobs.py` | Checkpoint, resume, and retries |
| `storage.py` | V2 path checks |
| `reporting.py` | Per-class target report |

Phase 16B proposed `data/v2/tmp/incoming`, `reference`, and `embeddings`. Phase 17A uses the layout below instead. Those older paths were not created.

| Path | Role |
| --- | --- |
| `data/v2/temporary/` | Future partial downloads |
| `data/v2/raw/` | Future untouched source files |
| `data/v2/validated/` | Accepted and flagged image bytes |
| `data/v2/manifests/` | JSONL sample records |
| `data/v2/metadata/` | Reserved for later source snapshots |
| `data/v2/jobs/` | Job checkpoints |
| `data/v2/logs/` | Reserved for later job logs |

`data/v2/` was not created during this phase. Tests use a temporary directory.

Writes are allowed only under `data/v2/` inside the project, or under a root that is completely outside the project. A path that enters `data/raw`, `data/splits`, `data/v1`, `outputs`, `app`, or `reports/dataset_preparation` is refused. `..` cannot escape the V2 root.

---

## 2. Data flow

1. An adapter describes a source and lists image metadata. Listing does not fetch pixels.
2. The registry blocks the source unless verification is `verified` and every license field is complete.
3. A job asks the adapter for bytes. The external adapter raises `AcquisitionNotAuthorized`.
4. SHA-256 is computed first. A hash that is already accepted becomes a `duplicate_reference` row. The second source is kept. The image is not counted again.
5. The file is decoded. JPEG and PNG only. Width and height must each be at least 224. A small image is rejected and is not resized.
6. A rejected image is written to the manifest with a reason. Its pixels are not copied into `validated/`.
7. A passing image gets a perceptual hash. A close hash is stored as `flagged_near_duplicate` and is not counted toward 1,000. The file is kept.
8. An eligible image is stored at `validated/{sha256}.{format}` and appended to the manifest.
9. The job writes `jobs/{job_id}.json` after each item.

---

## 3. License enforcement

Permissions are tri-state: `True`, `False`, or unknown (`None`). Unknown is not treated as allowed.

A source is eligible only when all of these are true:

- `verification_status` is `verified`.
- `license_id` is not blank, `unknown`, `not documented`, or `not_documented`.
- `license_url`, `attribution`, and `source_url` are present.
- `local_caching_allowed` is `True`.
- commercial use, derivatives, and redistribution are each `True` or `False`, not unknown.

`manual_review` and `blocked` cannot be acquired. An incomplete record stays ineligible even if someone marks it `verified`.

CC BY and CC BY-SA are different license ids. `licenses_can_be_combined` refuses a joint redistributable set when the license ids differ, when any source is ineligible, or when redistribution is not `True`.

Per-image `license_id` is stored on the sample. A blank or unknown per-image license is rejected before the bytes are fetched.

The Phase 16B catalog is not loaded as an eligible source. No source starts this phase as already acquired.

---

## 4. Deduplication

**SHA-256** is exact identity. The digest is stored on every sample. A second acceptance of the same digest is refused. The later source keeps a `duplicate_reference` row with `duplicate_of_sha256`.

**pHash** is a 64-bit hash: grayscale, resize to 32×32, DCT, keep the top-left 8×8, threshold against the median, store 16 hex characters. It uses Pillow and NumPy. No new package was added.

The default Hamming threshold is 10 (`phash_threshold` on the job). A match at distance greater than 0, or distance 0 with a different SHA-256, is a review flag. It is not proof that the files are identical, and the file is not deleted. Equal files are caught by SHA-256 before the perceptual hash.

Flagged rows have `eligible_for_target` false, so they cannot leak into a later split as a second counted sample of the same image. Split assignment itself is not implemented in this phase.

---

## 5. Job resume

A job id is a random hex string. The checkpoint stores the config snapshot, source ids, target classes, per-class target, counts, accepted SHA-256 values, processed ids (`source_id:source_image_id`), failures, status, and timestamps.

Statuses: `pending`, `running`, `paused`, `completed`, `failed`.

`checkpoint()` writes `jobs/{id}.json.tmp` and then replaces the JSON file.

`load()` restores that file and rebuilds the hash index from manifest rows that are `accepted` and eligible. An id already in `processed_ids` is skipped. A new id whose SHA-256 is already accepted becomes a duplicate reference, not a second accepted sample.

Retries: `max_retries` is the number of extra tries after the first failure. The default is 2, so a failing fetch is attempted 3 times. Delay is `backoff_base_seconds * 2^(attempt-1)` with a 0.5 second base. The sleeper is injected and does nothing unless a caller replaces it. There is no scheduler and no background service.

If retries run out, the failure reason is stored and `error_count` increases. The job stays able to continue unless `fail_on_exhausted_retry` is true, in which case status becomes `failed`.

A source that fails the license check increments both `rejected_count` and `error_count`. No manifest row is written, because there is no image yet.

---

## 6. Class report

`build_class_report` reads the approved 50 names from `reports/v2/phase16b_approved_taxonomy.csv` and the V2 manifest only. It does not read V1 images or V1 CSV files.

For each class it reports target 1,000, eligible count, rejected count, exact-duplicate count, near-duplicate flagged count, remaining target, source ids of eligible rows, license eligibility, and completion percent. Freshness known and unknown are counted only on eligible rows.

With an empty manifest every class is 0 eligible, 0 percent complete, and `no_acquired_source`. That is the current project state. `data/v2/` does not exist yet.

---

## 7. Known limitations

- No dataset adapter can download. Phase 17B must add one adapter per source without changing this core.
- The Phase 16B catalog is research, not a verified acquisition registry.
- Rejected image bytes are not stored. The manifest row is the record.
- Temporary files are not deleted by this package.
- The perceptual hash is a local DCT. It is not the `imagehash` library, and a close hash is not identity.
- Flat images can have a small Hamming distance even when the colors differ. Review still has to look at flagged pairs.
- Cross-split grouping is only prepared by the near-duplicate flag. The splitter is not built.
- One ineligible source increments both the rejected counter and the error counter.
- Embeddings, training, and freshness labels for the 29 new classes are out of scope.

---

## 8. Phase 17B prerequisites

Do not start acquisition until the user approves Phase 17B.

Before any download:

1. Register each source with a checked license URL, attribution, and an explicit verification date. Unknown stays blocked.
2. Decide, per source, whether commercial use, derivatives, redistribution, and local caching are allowed. Do not merge CC BY with CC BY-SA into one redistributable set.
3. Implement a source adapter that lists official image ids. Keep `fetch` behind the same eligibility gate.
4. Keep all bytes under `data/v2/`.
5. Re-run `tests/test_v2_collector.py` after each adapter.
6. Do not count a class as complete until eligible manifest rows for that canonical label reach 1,000.
