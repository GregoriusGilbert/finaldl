# FoodGuard AI — Evaluation Protocol

No Freshness44 metric in this repository is a model result. Unit tests feed integer lists and small `torch.nn` modules. Those numbers check the math. They are not accuracy, latency, or parameter counts for Custom CNN, ResNet18, or EfficientNet-B0 on the dataset.

## When a number is reportable

A comparison number is reportable only when it is read back from a file written by a real run:

- `outputs/<model>/summary.json` for training duration, parameter count, and the best validation epoch.
- `outputs/<model>/metrics.json` for test-split scores, written by `python -m foodguard.evaluate`.
- `outputs/<model>/confusion_fruit.png` and `confusion_freshness.png` for the figures.
- `outputs/comparison/comparison.md` only after all three `metrics.json` files exist.

If a checkpoint is missing, that model's cells stay empty. Do not fill them from the unit tests or from a partial zip.

## Tasks

Score each trained task on its own. If both heads were trained, report category and freshness separately, then the mean of the two macro F1 scores. A single combined accuracy is not enough to choose a model.

If the audit leaves only one task, report that task and do not publish a freshness table.

The decision split is the test split. Validation selects the checkpoint (`best.pt` by mean macro F1). Training-split scores may be logged to study overfitting and must be labeled as training scores.

## Metrics

`classification_scores` accepts any class list of length 2 or more, so the same function covers binary freshness and multiclass category. It returns:

| Field | Definition |
|---|---|
| `accuracy` | Exact-match rate. |
| `precision_macro`, `recall_macro`, `f1_macro` | Unweighted mean across classes. A rare class counts as much as a common one. |
| `precision_weighted`, `recall_weighted`, `f1_weighted` | The same class scores weighted by support. |
| `per_class` | Precision, recall, F1, and support for each class name. |
| `confusion_matrix` | Rows are actual classes, columns are predicted classes, in class-name order. `confusion_counts` returns the same matrix. |

Empty predictions, mismatched lengths, and indexes outside the class list raise `ValueError`.

Plots go through `save_confusion_matrix` and `save_training_curves`. The plot is a view of the matrix; the reported counts are the matrix in `metrics.json` once evaluation writes them. The current `evaluate.py` writer stores the `classification_scores` payload, which now includes the matrix and the weighted scores.

## Duration, latency, and size

| Quantity | What to cite for a real run | Helper that does not time a model |
|---|---|---|
| Training duration | `training_seconds` in `summary.json`, the wall clock around the epoch loop. | `sum_epoch_seconds` adds epoch durations the caller already recorded. An empty list is 0 because nothing was recorded. It is not a training measurement. |
| Inference latency | `single_image_inference_ms` from `measure_inference_ms` (warmup, then the mean of timed forwards of one tensor) and `batch_inference_ms_per_image` from the evaluation pass. Both require a loaded model. | `aggregate_latency_ms` summarizes a list of millisecond samples the caller supplies. It does not run a network. |
| Parameter count | `count_parameters`: total tensors, and the subset with `requires_grad`. Frozen ImageNet weights count in the total and not in the trainable total. | The unit test checks a `Linear(3, 2)` layer (8 parameters, 2 left trainable after the weight is frozen). That is not a backbone size. |

Report the device next to latency. A CPU timing and a GPU timing are different measurements.

## Overfitting

Use `history.csv` when a run has written it. Compare training loss with validation loss, and training macro F1 with validation macro F1. Describe the gap only from those columns.

## Selection

After the three test evaluations exist, `python -m foodguard.compare` writes the table. It names the highest test mean F1 and the lowest single-image latency separately. The demo checkpoint is chosen by reading accuracy, the train/validation gap, parameter count, and latency together. The highest F1 is not automatically the deployed model.

Gate 5 is still required before the Streamlit page is pointed at one Freshness44 checkpoint.
