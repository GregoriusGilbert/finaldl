# Model Implementation — FoodGuard AI (Phase 12)

## Multi-task contract

All backbones are wrapped in `MultiTaskClassifier` and return:

```python
{
    "produce_logits": Tensor[B, 21],
    "freshness_logits": Tensor[B, 2],
}
```

Legacy keys `fruit` / `freshness` mirror the produce/freshness logits for Streamlit compatibility.

## Backbones

| Model | Feature dim | Pretrained | Default LR |
|-------|------------:|------------|------------|
| Custom CNN (`CustomCNN`) | 256 | No | 1e-3 |
| ResNet18 | 512 | ImageNet | 1e-4 |
| EfficientNet-B0 | 1280 | ImageNet | 1e-4 |

Heads: dropout 0.3 → linear (produce / freshness).

Code: `foodguard/models.py`, `build_model()`.

## Checkpoints

Format v2 in `foodguard/checkpoints.py` stores produce/freshness class lists, manifest paths, optimizer/scheduler state, and `TrainConfig` snapshot.