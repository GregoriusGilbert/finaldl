# Phase 17A — Metadata schema

**Date:** 2026-12-11  
**Schema name:** `foodguard-v2-sample`  
**metadata_version:** `1`

V1 CSV and JSON manifests are not used and were not changed. V2 samples are append-only JSONL, one object per line, with sorted keys.

The image format field is `image_format`. The name `format` is not used, so it does not clash with Python's built-in.

---

## 1. Sample record

| Field | Rule |
| --- | --- |
| `sample_id` | Required. Random hex id |
| `sha256` | Required. Lowercase hex of the file bytes |
| `phash` | 16 hex characters when the image decoded. Empty when rejected before the hash |
| `source_id` | Required. Must match a registry record when a job writes the row |
| `dataset_name` | Source dataset name |
| `source_image_id` | Id inside that source |
| `source_url` | Page or dataset URL for this image |
| `local_path` | Path relative to `data/v2/`, or empty when no file was stored |
| `license_id` | License for this image. Not inherited silently from another image |
| `license_url` | Evidence URL |
| `attribution` | Required text from the source record or the image |
| `canonical_label` | One of the 50 approved names, or null for OOD |
| `freshness_label` | `fresh`, `rotten`, or null. No other token |
| `ood_group` | null, `unseen_produce`, `non_produce`, or `quality_reject` |
| `width`, `height` | Original pixels after a normal orientation read. Not upscaled |
| `image_format` | `JPEG` or `PNG` when decoding succeeded |
| `file_size_bytes` | Byte length of the payload |
| `validation_status` | `accepted`, `rejected`, `duplicate_reference`, or `flagged_near_duplicate` |
| `rejection_reason` | Empty when accepted. Otherwise a stable reason code |
| `acquisition_timestamp` | UTC `YYYY-MM-DDTHH:MM:SSZ` |
| `metadata_version` | Must be `1` |
| `source_label` | Label text from the source, kept separate from the canonical name |
| `phash_distance` | Hamming distance to the matched sample, or null |
| `near_duplicate_of` | `sample_id` of the earlier image, or empty |
| `duplicate_of_sha256` | SHA-256 of the already accepted file, or empty |
| `eligible_for_target` | True only for `accepted` rows that count toward 1,000 |

---

## 2. Label rules

`validate_sample` raises `ManifestError` and does not append the row when a rule fails.

- A known produce sample (`ood_group` null) must use one of the 50 names in `reports/v2/phase16b_approved_taxonomy.csv`. Names keep their spaces and capitals, such as `Bell Pepper`.
- Freshness is `fresh`, `rotten`, or null. `stale` is rejected. Null is allowed, because the 29 new classes do not have a freshness source yet.
- If `ood_group` is set, `canonical_label` must be null or empty, and `freshness_label` must be null.
- An unknown sample cannot receive a known produce name.
- `source_label` can keep the original folder or caption when a mapping is needed.

OOD groups:

| Group | Meaning |
| --- | --- |
| `unseen_produce` | Produce that is not one of the 50 classes |
| `non_produce` | Not produce |
| `quality_reject` | Low-quality or ambiguous image |

---

## 3. Image validation result

`validate_image_bytes` always returns a record. It does not drop the file quietly.

| Field | Meaning |
| --- | --- |
| `accepted` | True only when every check passed |
| `rejection_reason` | `empty_file`, `file_too_large`, `unsupported_format`, `corrupt_image`, `empty_dimensions`, `too_many_pixels`, `below_minimum_resolution`, or empty |
| `width`, `height` | Original size when the file decoded. `0` when it did not |
| `image_format` | Pillow format, or empty |
| `file_size_bytes` | Payload length |
| `validated_at` | UTC timestamp |
| `rgb_convertible` | True when conversion to RGB succeeded |

Minimum width is 224 and minimum height is 224. A 100×100 file is rejected with its real size still recorded. Optional `max_bytes` is off unless the job config sets it. The default pixel cap is 40,000,000.

---

## 4. Source record

| Field | Meaning |
| --- | --- |
| `source_id` | Stable id |
| `dataset_name` | Dataset title |
| `provider` | Publisher |
| `source_url` | Official URL |
| `license_id` | SPDX-style or documented id. Unknown ids are blocked |
| `license_url` | License evidence |
| `attribution` | Required credit text |
| `commercial_use_allowed` | True, False, or null |
| `derivatives_allowed` | True, False, or null |
| `redistribution_allowed` | True, False, or null |
| `local_caching_allowed` | True, False, or null. Only True may cache |
| `verification_status` | `verified`, `manual_review`, or `blocked` |
| `verification_date` | Date the evidence was checked |
| `notes` | Free text |
| `acquisition_method` | How a later adapter would obtain files. Empty until then |
| `class_names` | Class names this source claims to contain |

---

## 5. Job checkpoint

Stored at `data/v2/jobs/{job_id}.json`.

| Field | Meaning |
| --- | --- |
| `job_id` | Unique hex id |
| `status` | `pending`, `running`, `paused`, `completed`, or `failed` |
| `config` | Snapshot of targets, retries, backoff, pHash threshold, and optional `max_bytes` |
| `source_ids` | Sources this job may read |
| `target_classes` | Canonical classes in scope |
| `per_class_target` | Default 1000 |
| `accepted_count` | Eligible accepted rows created by this job |
| `rejected_count` | Validation or license rejections |
| `duplicate_count` | Exact SHA-256 repeats |
| `near_duplicate_count` | pHash flags |
| `error_count` | Fetch, license, or retry failures |
| `last_processed_source_identifier` | `source_id:source_image_id` |
| `accepted_sha256` | Hashes already accepted. Resume will not accept them again |
| `processed_ids` | Ids already handled. Resume skips them |
| `failures` | Reason, attempt count, backoff, and time |
| `created_at`, `updated_at` | UTC timestamps |
