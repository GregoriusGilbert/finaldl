# Preprocessing Strategy — Freshness44 (specification only)

Applies at **train/val/test load time**; raw files under `data/raw/` are never overwritten.

## Input

- Path from manifest (Phase 11)  
- Native sizes: median ~298×258; range 80×95 to 8000×6000 (audit)

## Decode & color

| Mode | Count (audit) | Policy |
|------|--------------:|--------|
| RGB | 52,292 | Use as-is |
| L (grayscale) | 1,188 | Convert to RGB (`PIL.Image.convert("RGB")`) |
| RGBA | 135 | Composite onto white background: `Image.alpha_composite` on RGBA over `(255,255,255,255)` then drop alpha |
| CMYK | 1 | Convert to RGB via PIL (`convert("RGB")`) — file: `freshCarrot (545).jpg` |

Unreadable files: log path + raise `ValueError` in training loader (audit found 0 corrupt).

## Geometry (all backbones)

**Selected policy:** Aspect-ratio-preserving **letterbox pad** to square, then **resize to 224×224** (matches existing `foodguard.data` `pad_to_square` + `Resize` pattern).

- Pad color: ImageNet mean in 0–255 ≈ `(124, 116, 104)` (`PAD_COLOR` in `foodguard.config`).  
- Resize interpolation: **bilinear** (`PIL.Image.BILINEAR` / `torchvision.transforms.InterpolationMode.BILINEAR`).  
- Rationale: Reduces fruit distortion vs naive stretch; same geometry for Custom CNN and torchvision backbones.

*Not selected:* Direct resize to 224×224 without padding (rejected: variable aspect ratios would skew shape cues).

## Normalization (model-specific)

| Backbone | Normalization |
|----------|----------------|
| Custom CNN | Train from scratch: **ImageNet mean/std** recommended for fair comparison and compatibility with torchvision utilities: mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| ResNet18 | `ResNet18_Weights.IMAGENET1K_V1` transforms mean/std (same numeric values as above) |
| EfficientNet-B0 | `EfficientNet_B0_Weights.IMAGENET1K_V1` mean/std (same values) |

Inference and Streamlit (future alignment): same deterministic path as val/test.

## Augmentation (training only — not applied in Phase 10)

Proposed `torchvision` composition on **train** split only:

| Transform | Parameters | Notes |
|-----------|------------|--------|
| RandomHorizontalFlip | p=0.5 | OK for produce photos |
| RandomRotation | ±15° | Conservative |
| ColorJitter | brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02 | Mild |
| RandomResizedCrop | scale=(0.9, 1.0) | Mild; applied **after** pad+resize pipeline alternative: apply on padded square before final resize — **Phase 11:** implement as jitter on 224 tensor crop |

Val/test: pad → resize 224 → to tensor → normalize only.

## Consistency checklist

- [ ] Same `image_size=224` in all three configs  
- [ ] Same pad color and interpolation across splits  
- [ ] No augmentation on val/test  
- [ ] CMYK/grayscale/RGBA paths covered in unit tests (`foodguard.validate` / data loader tests)