# Phase 14A — Pre-evaluation validation

**Timestamp (UTC):** 2026-12-10T14:35:09Z
**Status:** PASS

## Command
`/home/kenji/Documents/Kuliah/Semester 5/Deep Learning/Deep Learning Project (Food Guard Ai)/.venv/bin/python /home/kenji/Documents/Kuliah/Semester 5/Deep Learning/Deep Learning Project (Food Guard Ai)/scripts/run_phase14a_test_evaluation.py`

## Checks
- Test manifest: `/home/kenji/Documents/Kuliah/Semester 5/Deep Learning/Deep Learning Project (Food Guard Ai)/data/splits/freshness44/test.csv` (8040 rows)
- Produce classes in test: 21
- Freshness classes in test: 2
- Path overlap (train/val/test): {'train_val': 0, 'train_test': 0, 'val_test': 0}
- Cross-split SHA-256 groups: **0**
- Device: cuda
- Preprocessing: build_preprocess_transforms(test, augment=False)

## Checkpoints

- **custom_cnn**: ok=True epoch=18 best_val_mean_f1=0.942195083603764
- **resnet18**: ok=True epoch=18 best_val_mean_f1=0.9942935585509074
- **efficientnet_b0**: ok=True epoch=16 best_val_mean_f1=0.9963500023038898
