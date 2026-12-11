# Phase 14B — Streamlit Application Integration

**Completed:** 2026-12-10  
**Selected model:** EfficientNet-B0 (`outputs/experiments/efficientnet_b0/best.pt`)  
**No training or checkpoint modification.**

## Implementation plan (executed)

1. Inspected `app/streamlit_app.py` (legacy 8-fruit copy, sidebar checkpoint picker, `foodguard.inference.predict_image`).
2. Aligned inference with Phase 12 preprocessing (`foodguard.preprocessing`) and Phase 13 checkpoints (`load_model_from_checkpoint` for format 2).
3. Default UI checkpoint → EfficientNet-B0 best; 21 produce + 2 freshness labels from checkpoint / `label_mapping.json`.
4. Added `tests/test_app_inference.py` and documentation updates.

## Application architecture

```
app/streamlit_app.py     # UI: upload, Analyze button, results
foodguard/inference.py   # load_checkpoint, predict_image, logit validation
foodguard/preprocessing.py  # RGB decode, letterbox, 224×224, ImageNet norm
foodguard/checkpoints.py    # load_model_from_checkpoint (EfficientNet weights)
foodguard/validate.py       # Upload validation (JPG/PNG, size limits)
```

Entry: from project root:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## Model integration

- Checkpoint: `outputs/experiments/efficientnet_b0/best.pt` (epoch 16, format 2).
- Loaded via `@st.cache_resource` + `foodguard.inference.load_checkpoint`.
- `model.eval()`; forward under `torch.inference_mode()`.
- CPU/CUDA via `foodguard.device.get_device()`.
- **No random-weight fallback** — missing or invalid checkpoint shows `st.error`.

Other checkpoints (`custom_cnn`, `resnet18`) are **not modified**; path field allows manual override for demos only.

## Preprocessing flow

1. `foodguard.validate.inspect_image` — decode upload to RGB (OpenCV/PIL checks).
2. `decode_to_rgb` — grayscale / RGBA / CMYK handling (policy parity).
3. `build_preprocess_transforms("test", augment=False)` — letterbox, 224 bilinear, normalize.

Matches training/Phase 14A evaluation (no augmentation).

## Inference flow

1. Batch size 1 tensor on selected device.
2. Read `produce_logits` (21) and `freshness_logits` (2).
3. Validate shapes and finite values.
4. Softmax → predicted class + **model confidence** (not calibrated probability).
5. Optional top-3 produce classes returned for UI.

## UI features

- Header: FoodGuard AI + short description.
- File uploader (JPG/JPEG/PNG) + image preview.
- Primary **Analyze image** button.
- Produce section: prediction, confidence %, top-3.
- Freshness section: Fresh (green) / Rotten (red) styling.
- Sidebar: model name, checkpoint path, list of 21 produce classes.
- Disclaimer: not food safety certification; confidence wording.

## Error handling

| Case | Behavior |
|------|----------|
| No upload | Info message |
| Unsupported/corrupt/empty image | `st.error` from `inspect_image` |
| Missing checkpoint | Sidebar + result `st.error` |
| Invalid checkpoint / logits | `st.error` with exception message |
| CUDA unavailable | Automatic CPU fallback |

## Testing (2026-12-10)

**`tests/test_app_inference.py`:** 9/9 passed (CPU).

Covers: checkpoint load, 21+2 outputs, RGB/grayscale/RGBA, preprocessing shape, confidence bounds, NaN logits, missing checkpoint, label order, empty upload.

**Full suite:** 42 tests run — **39 passed**, **3 errors** in `test_training_pipeline` (CUDA model + CPU input in smoke subtests when GPU is available; pre-existing, unrelated to Streamlit).

**Manual smoke:**

```text
.venv/bin/python -c "… load_checkpoint(DEFAULT) … predict_image …"  # OK on CPU
.venv/bin/streamlit run app/streamlit_app.py --server.headless true   # server started OK
```

## Known limitations

- Demo only; Freshness44 domain.
- Phase 11 pHash cross-split note remains relevant for reported benchmark metrics (not re-evaluated in app).
- Single default checkpoint in UI (EfficientNet-B0).
- Test manifest **not** used for app inference.

## Acceptance criteria

| Criterion | Status |
|-----------|--------|
| Streamlit starts | Yes |
| EfficientNet `best.pt` loads | Yes |
| 21 + 2 classes | Yes |
| Phase 12 preprocessing | Yes |
| Both heads + confidence UI | Yes |
| CPU inference | Yes |
| Error handling | Yes |
| Tests documented | Yes |
| No train/ckpt/manifest changes | Yes |

**Phase 15 not started.**