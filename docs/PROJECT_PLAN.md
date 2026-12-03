# FoodGuard AI — Project Plan

The published repository is in Phase 1. A local prototype of the application and model code exists, but it is not part of this commit and it has not been trained on an audited dataset.

## Phase 1 — Project setup and documentation

**Depends on:** GitHub repository `GregoriusGilbert/finaldl`.

**Work:** Publish this documentation baseline. Exclude data, weights, secrets, skills, and scripts.

**Done when:** `main` contains the README, `.gitignore`, and the documents in `docs/`, and a clone of this commit does not contain those excluded files.

## Phase 2 — Dataset download and audit

**Depends on:** Phase 1 and a complete Freshness44 zip.

**Work:** Finish or replace the local download. Confirm the license. List every class, parse category and freshness, resolve `Grape`/`Grapes`, and decide whether non-fruit categories stay in scope. Check corrupt files and duplicates.

**Done when:** [DATASET.md](DATASET.md) is updated with the certified label map. Counts are added only from a zip that opens.

## Phase 3 — Data preprocessing

**Depends on:** The certified label map.

**Work:** Build the shared 70/15/15 split and the 224×224 preprocessing path. Confirm that an image cannot appear in two partitions.

**Done when:** One split file is saved outside Git and a class-count table exists for train, validation, and test.

## Phase 4 — Model implementation

**Depends on:** The label map, because the category head size must match it.

**Work:** Align the custom CNN, ResNet18, and EfficientNet-B0 with the audited classes. Keep two heads only if both labels exist.

**Done when:** Each model runs a forward and backward pass on a batch from the audited split. The local eight-fruit head is not reused unchanged if the audit disagrees with it.

## Phase 5 — Training and experimentation

**Depends on:** Phase 3 and Phase 4. Use a GPU PyTorch install for the reported runs. The inspected local environment is a CPU build.

**Work:** Train all three models on the same split with Adam and the documented loss.

**Done when:** Each model has a selected checkpoint, a loss curve, and a record of duration and parameter count.

## Phase 6 — Evaluation and comparison

**Depends on:** The three checkpoints and the untouched test split.

**Work:** Compute accuracy, precision, recall, F1, and confusion matrices. Measure single-image latency. Write the comparison from those outputs.

**Done when:** The comparison file contains only measured numbers, and the team records which checkpoint will be demoed.

## Phase 7 — Streamlit integration

**Depends on:** The selected checkpoint and its class names.

**Work:** Point the running application at that checkpoint. The local page already implements upload, a 10 MB limit, validation, two result areas, and the disclaimer.

**Done when:** An upload of a supported image shows the audited labels and confidences, and an unsupported file shows an error.

## Phase 8 — QA and final documentation

**Depends on:** Phases 6 and 7.

**Work:** Repeat the upload checks, confirm the disclaimer, and update the docs so status labels match the code that was actually submitted.

**Done when:** The repository documents the real label set, the selected model, and the commands needed to reproduce evaluation. Secrets and data remain untracked.

## Phase 9 — Demo video and final submission

**Depends on:** Phase 8.

**Work:** Record the demo, finish the research report, and prepare the presentation.

**Done when:** The course deliverables cite the measured comparison and the running application, and they do not include placeholder metrics.
