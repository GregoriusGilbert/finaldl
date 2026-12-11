# FoodGuard AI — Model Architecture

The working copy already contains one package, `foodguard`. A second `src/` tree was not added. Streamlit imports `foodguard.config`, `foodguard.inference`, `foodguard.validate`, and, through inference, `foodguard.data`, `foodguard.device`, and `foodguard.models`. Those modules were left in place.

## Module map

| Concern | Module | Responsibility |
|---|---|---|
| Configuration | `foodguard/config.py` | Prototype class tuples, image size, `TrainConfig`. |
| Experiment proposal | `foodguard/experiments.py`, `configs/*.json` | Shared settings and the three backbone files. Rejects a label map unless an audit report file is passed in. |
| Dataset loading | `foodguard/data.py` | Folder discovery, stratified split, `FruitDataset`, loaders. |
| Preprocessing | `foodguard/data.py` (`SquarePad`, `build_transforms`) | EXIF orientation is applied in the dataset. Pad to a square, resize, ImageNet normalize. Flip and color jitter on train only. |
| Models | `foodguard/models.py` | Custom CNN, ResNet18, EfficientNet-B0, two linear heads, multi-task cross-entropy. |
| Training | `foodguard/train.py` | Adam loop, early stopping, `best.pt` / `last.pt`. Does not launch itself during preparation. |
| Evaluation | `foodguard/evaluate.py`, `foodguard/metrics.py` | Scores, confusion matrices, curves. |
| Visualization | `foodguard/metrics.py` | Confusion-matrix PNG and loss / F1 curves. |
| Checkpoints | `foodguard/train.py`, `foodguard/inference.py` | Save and reload `state_dict` plus the class names stored in the file. |
| Comparison | `foodguard/compare.py` | Table from real `metrics.json` files only. |
| Device and seed | `foodguard/device.py` | CPU or CUDA, deterministic flags. |
| Application | `app/streamlit_app.py` | Upload page. Not edited in this preparation pass. |

## Shared trunk

```text
image tensor (3 × H × W)
    -> one backbone
    -> vector
    -> dropout + linear category head
    -> dropout + linear freshness head
```

`build_model(name, pretrained=..., dropout=..., num_fruits=..., num_freshness=...)` sizes the heads from the arguments. The defaults, `len(FRUIT_CLASSES)` and `len(FRESHNESS_CLASSES)`, are the prototype vocabulary. They are the wrong counts to report for Freshness44 until the audit replaces them.

The freshness head stays in the graph only when the audit supports a freshness label. If it does not, the study trains the category head alone and records that limit. The JSON proposal therefore uses `"multi_task": "conditional"` and `"label_map": null`.

## Custom CNN

From-scratch baseline in `CustomCNN`.

- Four stages. Each stage is 3×3 convolution (no bias), batch norm, ReLU, and 2×2 max pool.
- Channel widths: 3 → 32 → 64 → 128 → 256.
- Adaptive average pool to 1×1, then a 256-d vector.
- No ImageNet weights. `pretrained=true` is ignored for this name inside the training entry point.
- Proposed learning rate: 1e-3.

Adaptive pooling means a different resized input still yields 256 features. The experiment still resizes every model to 224 so the comparison is not mixed with a resolution change.

## ResNet18

`torchvision.models.resnet18`. The final fully connected layer is replaced with `Identity`. The vector width is `fc.in_features` (512 in the current torchvision ResNet18). ImageNet initialization is the proposal (`pretrained: true`). Learning rate: 1e-4.

If the weight download fails, the loader raises and tells the operator to pass `--no-pretrained`. That fallback is a different experiment and must be labeled as training from scratch.

## EfficientNet-B0

`torchvision.models.efficientnet_b0`. The classifier is replaced with `Identity`. The vector width is the original classifier linear layer's `in_features` (1280 in the current torchvision EfficientNet-B0). ImageNet initialization is the proposal. Learning rate: 1e-4. The same from-scratch fallback rule applies.

## Checkpoint contract

`best.pt` and `last.pt` store `format`, `model_name`, `state_dict`, `dropout`, `image_size`, normalization mean and standard deviation, the class-name lists, the data and split paths, and the config dict. Reload builds the same backbone with `pretrained=False` and loads the saved tensors.

Until the audit, a checkpoint written by the current training entry point would copy the prototype class tuples. Do not train that entry point on Freshness44 until those tuples are replaced by the audited names.

## What this pass did not do

- Did not add a fourth backbone.
- Did not change head code to a guessed Freshness44 class count.
- Did not wire cosine annealing into `fit`.
- Did not start training or download weights.
