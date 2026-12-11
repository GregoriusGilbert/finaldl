# Training Pipeline — Freshness44

## Data source

CSV manifests only (no filesystem discovery):

- `data/splits/freshness44/train.csv`
- `data/splits/freshness44/validation.csv`
- `data/splits/freshness44/test.csv`

Loader: `foodguard/manifest_dataset.py`.

## Loss

`foodguard/losses.py` — inverse-frequency `CrossEntropyLoss` weights computed from **train manifest only**:

`L = λ_produce·CE_produce + λ_freshness·CE_freshness` (λ = 1.0 / 1.0).

## Engine

`foodguard/training_engine.py` — `fit_freshness44()`:

- Adam, weight decay 1e-4.
- `CosineAnnealingLR` stepped once per epoch (`T_max=epochs`, `eta_min=lr/100`).
- Early stopping on validation **mean macro F1** (produce + freshness), patience 5.
- Checkpoints: `outputs/experiments/<model>/best.pt`, `last.pt`, `history.csv`.

`foodguard/train.py` routes to this engine when `use_manifest_splits=True` and manifest dir exists.

## Future training commands (do not run without Phase 13 approval)

```bash
.venv/bin/python -m foodguard.train --model custom_cnn
.venv/bin/python -m foodguard.train --model resnet18
.venv/bin/python -m foodguard.train --model efficientnet_b0
```

Legacy JSON splits: `--legacy-split`.

## Limitations

Phase 11 documented residual **pHash cross-split** similarity; SHA-256 groups are enforced at split time only.