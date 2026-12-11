# Phase 15A — Application Smoke Test

**Date:** 2026-12-11  
**Model:** `outputs/experiments/efficientnet_b0/best.pt`

## Test matrix

| Check | Method | Result |
|-------|--------|--------|
| App module present | Filesystem | **PASS** |
| Streamlit server startup | CLI: `streamlit run app/streamlit_app.py --server.headless=true --server.port=9876` (8s) | **PASS** — Uvicorn started, then stopped |
| Model load (CPU) | `tests/test_app_inference.py` + manual `load_checkpoint` | **PASS** |
| Model load (CUDA) | Manual `load_checkpoint` on GPU | **PASS** |
| RGB inference | Automated unittest + synthetic 256×256 | **PASS** |
| Grayscale / RGBA | Automated unittest (`decode_to_rgb` + predict) | **PASS** |
| CMYK | `tests/test_preprocessing.py` (decode + 224 tensor) | **PASS** (not re-run through Streamlit) |
| Corrupt / empty upload | `tests/test_validate.py`, `test_app_inference.InvalidImageTests` | **PASS** |
| Unsupported format | `tests/test_validate.py` | **PASS** |
| Missing checkpoint | `tests/test_app_inference.MissingCheckpointTests` | **PASS** |
| Produce + freshness labels | Unittest shape checks (21 + 2 probs) | **PASS** |
| Top-3 produce | Unittest `len(top_k)==3` | **PASS** |
| Confidence in [0,1] | Unittest | **PASS** |
| Real dataset image (smoke) | CLI: first row of `test.csv` (`20190809_115547.jpg`, GT Apple/Fresh) | **PASS** — pred Apple/Fresh (smoke only, not evaluation) |
| Analyze button / repeated uploads | — | **NOT TESTED** (browser) |
| Sidebar checkpoint picker | — | **NOT TESTED** (browser) |
| Full UI layout / disclaimer text | — | **NOT TESTED** (browser) |

## Classification of test types

- **Automated:** `tests/test_app_inference.py` (8 tests when checkpoint present), `tests/test_validate.py`, `tests/test_preprocessing.py`.
- **CLI smoke:** Streamlit startup command; one manifest image prediction via Python REPL.
- **Browser / UI:** **Not performed** in Phase 15A (no interactive Streamlit session audited).

## Notes

- Smoke test on a **test-split** image is labeled as connectivity/behavior check only; metrics are unchanged from Phase 14A.
- Synthetic images used in unit tests are outside manifest splits.

## Conclusion

Server startup and **real-checkpoint inference** (CPU and CUDA) **PASS**. Error-handling paths covered by unit tests. **Browser interaction NOT TESTED** — recommend manual UI check before demo video (Phase 15B+).