# Phase 15A — Final QA Report

**Project:** FoodGuard AI (COMP6826001)  
**Date:** 2026-12-11  
**Application model:** EfficientNet-B0 (`outputs/experiments/efficientnet_b0/best.pt`)

## 1. Executive summary

Phase 15A technical QA completed on the local working tree. **Repository structure, checkpoints, data/preprocessing consistency, inference path, and automated tests are in good shape.** One pre-existing test bug (CUDA vs CPU tensor mismatch after checkpoint reload) was fixed in test code only. **Full suite: 45/45 passed** on the audit machine (CUDA available). Checkpoint SHA-256 hashes unchanged. README and operational docs updated. **Browser-based Streamlit UI was not manually tested.**

**Overall QA status:** **PASS** with **WARNING** on Git tracking breadth and manual UI verification.

**Ready for Phase 15B (submission prep):** **YES** — technically, pending human approval and optional manual UI pass.

---

## 2. Repository audit

**Status:** **PASS** (see `phase15a_repository_audit.md`)

Highlights: `foodguard/`, `app/`, `configs/`, `tests/`, `reports/`, `outputs/` present; canonical inference in `foodguard/inference.py`; legacy `FRUIT_CLASSES` retained in prototype modules; absolute paths only in audit report metadata.

---

## 3. CUDA/CPU test investigation

**Status:** **PASS** (fixed)

| Item | Detail |
|------|--------|
| Symptom | 3 subTest **errors** in `TrainingPipelineSmokeTests.test_forward_backward_scheduler_and_checkpoint` |
| Root cause | After `load_model_from_checkpoint(path)` without `device`, model moved to **CUDA** via `get_device()`, but replay used **CPU** `batch["image"]` |
| Classification | **Test setup bug**, not production training engine defect |
| Fix | Move batch to `load_device`: `batch["image"].to(load_device)`; added regression tests for explicit CPU load and default device |
| Backup | `tests/test_training_pipeline.py.bak.phase15a` |
| Production change | None |

**Full suite (CUDA machine):** 45 tests, **OK** (~7.7s).

---

## 4. Checkpoint integrity

**Status:** **PASS** (see `phase15a_checkpoint_integrity.md`)

| Checkpoint | SHA-256 (before = after) |
|------------|--------------------------|
| custom_cnn | `31b99122…09c0a6` |
| resnet18 | `6223ededd…476c3b` |
| efficientnet_b0 | `2fc04310…a07ae` |

All load with format 2, **21 + 2** outputs; EfficientNet loads through app `load_checkpoint` on CPU and CUDA.

---

## 5. Data and preprocessing integrity

**Status:** **PASS** (see `phase15a_data_preprocessing_audit.md`)

53,612 manifest rows; 21 produce / 2 freshness; inference preprocessing matches eval (`test`, no augment).

---

## 6. Streamlit smoke tests

**Status:** **PASS** (automated/CLI); **NOT TESTED** (browser UI)

See `phase15a_application_smoke_test.md`.

---

## 7. Reproducibility

**Status:** **PASS** (see `phase15a_reproducibility.md`)

Python 3.12.16, torch 2.6.0+cu124, documented commands match repo.

---

## 8. Documentation readiness

**Status:** **PASS** with warnings (see `phase15a_documentation_audit.md`)

`README.md`, `data/README.md`, `docs/DEVELOPMENT_STATUS.md` updated.

---

## 9. Files modified (Phase 15A)

| File | Reason |
|------|--------|
| `tests/test_training_pipeline.py` | Fix device alignment on checkpoint replay; add regression tests |
| `tests/test_training_pipeline.py.bak.phase15a` | Backup before edit |
| `README.md` | Accurate project/install/run/test documentation |
| `data/README.md` | Splits section current |
| `docs/DEVELOPMENT_STATUS.md` | Phase 15A test status |
| `reports/qa/*.md` | QA deliverables (this report set) |

**Not modified:** checkpoints, manifests, `label_mapping.json`, training code behavior, Phase 13/14A metrics artifacts.

---

## 10. Test results

| Suite | Environment | Result |
|-------|-------------|--------|
| `unittest discover -s tests` | CUDA available (RTX 4060) | **45 passed, 0 failed** |
| Prior baseline (pre-fix) | Same | 40 passed, 3 errors |

---

## 11. Known issues

| Issue | Severity |
|-------|----------|
| Streamlit UI not browser-tested in 15A | Low — inference path tested |
| `scripts/` gitignored | Medium for clone-repro without doc |
| Legacy `FRUIT_CLASSES` / `foodguard.data` vs manifest path | Low — documented |
| pHash cross-split overlap (Phase 11) | Low — documented leakage risk |
| Absolute paths in some JSON reports | Low — manifests use relative paths |

---

## 12. Remaining risks

- Submitters must supply data + checkpoints locally (not in Git).
- Dependency lower bounds only — versions may drift on fresh install.
- Manual demo may reveal UI-only issues.

---

## 13. Acceptance criteria checklist

| Criterion | Status |
|-----------|--------|
| Repository audit completed | **PASS** |
| CUDA/CPU errors investigated | **PASS** |
| Safe fix applied | **PASS** |
| Full test suite executed | **PASS** (45/45) |
| Checkpoint hashes unchanged | **PASS** |
| All three checkpoints load | **PASS** |
| 21 + 2 outputs verified | **PASS** |
| Preprocessing consistency | **PASS** |
| Streamlit startup verified | **PASS** |
| Real checkpoint inference | **PASS** (CPU + CUDA) |
| Error handling checked | **PASS** (unit tests) |
| Reproducibility doc | **PASS** |
| README / docs reviewed | **PASS** |
| Final QA report | **PASS** |

---

## 14. Final readiness assessment

**Phase 15A:** **COMPLETE**  
**Phase 15B:** Await explicit user approval. Do not start report/video/submission automatically.