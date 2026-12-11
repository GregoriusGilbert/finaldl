# Evaluation Pipeline

## Metrics

`foodguard/metrics.py` — per-task accuracy, macro precision/recall/F1, per-class table, confusion matrix helpers.

## Manifest evaluation

`foodguard/evaluation_engine.py` — `evaluate_manifest_checkpoint()` loads a checkpoint and a single CSV manifest (typically **test**). Does not participate in training or checkpoint selection.

## Future test evaluation (after training approval)

```python
from pathlib import Path
from foodguard.evaluation_engine import evaluate_manifest_checkpoint

metrics = evaluate_manifest_checkpoint(
    Path("outputs/experiments/resnet18/best.pt"),
    Path("data/splits/freshness44/test.csv"),
    split_name="test",
)
```

Use **validation** only for hyperparameter decisions during development; **test** once per model for reporting.