# Phase 15A — Checkpoint Integrity

**Date:** 2026-12-11  
**Policy:** No checkpoint files modified during QA.

## SHA-256 verification

Hashes recorded **before** and **after** Phase 15A QA (identical).

| Checkpoint | SHA-256 |
|------------|---------|
| `outputs/experiments/custom_cnn/best.pt` | `31b99122a99f642ab93de6b0f583bc55bad663c242ea0ce4f4031d595f09c0a6` |
| `outputs/experiments/resnet18/best.pt` | `6223ededd7878f059021638a0fe93fb931ec53213058a06b1982f3b340476c3b` |
| `outputs/experiments/efficientnet_b0/best.pt` | `2fc04310c3ad1667cd4506369b0e7772afc91aed59d416e5c070638f521a07ae` |

**Status:** **PASS** — unchanged.

## Format and metadata

All three checkpoints:

| Field | Value |
|-------|--------|
| `format` | 2 |
| `num_produce` | 21 |
| `num_freshness` | 2 |
| `produce_classes` / `freshness_classes` | Present (aligned with `label_mapping.json`) |
| `mean` / `std` | ImageNet normalization |
| `image_size` | 224 |
| `state_dict` | Loads without key mismatch |

## Per-model summary

| Model | Epoch (saved) | Best val mean macro F1 | Parameters (total / trainable) |
|-------|---------------|------------------------|--------------------------------|
| custom_cnn | 18 | 0.9422 | 394,807 / 394,807 |
| resnet18 | 18 | 0.9943 | 11,188,311 / 11,188,311 |
| efficientnet_b0 | 16 | 0.9964 | 4,037,011 / 4,037,011 |

## Forward pass verification

Loaded with `load_model_from_checkpoint(..., device=cpu)` and `foodguard.inference.predict_image`:

| Model | Produce logits | Freshness logits |
|-------|----------------|------------------|
| custom_cnn | 21 | 2 |
| resnet18 | 21 | 2 |
| efficientnet_b0 | 21 | 2 |

## Application inference path

`foodguard.inference.load_checkpoint` → `load_model_from_checkpoint` for format ≥ 2:

- EfficientNet-B0: **PASS** on CPU and CUDA (CUDA run on RTX 4060 Laptop GPU during QA).

## Label mapping consistency

Checkpoint `produce_classes` order matches `produce_class_names(load_label_mapping())` (verified in `tests/test_app_inference.py`).

## Conclusion

**PASS** — All three checkpoints readable, architecturally consistent, 21+2 outputs, hashes stable.