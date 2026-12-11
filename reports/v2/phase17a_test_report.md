# Phase 17A — Test report

**Date:** 2026-12-11  
**Machine:** local project `.venv` (Python 3.12, Pillow 13.0.0, NumPy 2.5.4)  
**Images:** synthetic PNGs created in memory and in temporary directories. No download.

## Commands

Collector tests:

```bash
.venv/bin/python -m unittest tests.test_v2_collector -v
```

Exit code **0**. **22 tests**, about **0.404 s**, all OK.

Full suite, including the existing V1 tests:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Exit code **0**. **67 tests**, **9.546 s**, all OK. The previous recorded V1 count was 45. The 22 new tests account for the difference. GPU was not required.

`data/v2/` was absent after the run. Tests did not write into the project tree.

## What was checked

| Requirement | Test |
| --- | --- |
| Source registry validation | Incomplete attribution and `manual_review` stay ineligible |
| Unknown license blocks acquisition | `license_id=unknown` is ineligible even when marked verified |
| Valid source eligibility | Complete CC BY record is eligible |
| CC BY is not combined with CC BY-SA | `mixed_licenses` |
| Image decoding | 224×224 PNG accepted, original size kept |
| Minimum dimensions | 100×100 rejected as `below_minimum_resolution` |
| Corrupt and empty files | `corrupt_image`, `empty_file` |
| Optional size limit | `file_too_large` still returns the byte size |
| SHA-256 duplicates | Second source becomes `duplicate_reference`; accepted count stays 1 |
| pHash | Identical stripes distance 0. Horizontal vs vertical stripes distance above 10. A 4-pixel edit on a gradient is flagged and not counted |
| Manifest schema | 50 taxonomy names load. Null, `fresh`, and `rotten` are valid |
| Invalid canonical label | `Not A Fruit` raises `ManifestError` |
| Invalid freshness | `stale` raises `ManifestError` |
| OOD rules | Known label or freshness on an OOD row is rejected. `quality_reject` with both null is accepted |
| Job creation and checkpoint | Status starts `pending`. JSON checkpoint reloads |
| Resume | The same source id is skipped. Accepted hash count stays 1 |
| Retry limit | 3 attempts, two backoff delays, then `failed` when fail-on-exhausted is set |
| Class report | 50 rows, target 1,000, eligible 0 on an empty manifest. A flagged near-duplicate does not increase the eligible count |
| V2 path isolation | `../` and a root inside `data/raw` raise `PathIsolationError` |
| No V1 write | A planted V1 file still contains its original bytes |
| External fetch | `ExternalSourceAdapter.fetch` raises and lists no images |

## Limitation of this run

These tests prove the collector rules on synthetic bytes. They do not prove that any real dataset has 1,000 usable images.
