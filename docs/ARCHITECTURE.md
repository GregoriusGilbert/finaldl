# FoodGuard AI — Architecture

Components are marked **Implemented locally** or **Planned**. Local components are in the working copy only. This commit does not publish their source.

## System

```text
Browser
  -> Streamlit upload and validation
    -> shared preprocessing
      -> PyTorch checkpoint
        -> category scores
        -> freshness scores
```

The freshness head is included only if the audited dataset provides a freshness label.

## Streamlit interface

**Implemented locally.** The process is serving http://127.0.0.1:8501. The page accepts JPG, JPEG, and PNG up to 10 MB, shows the image, and shows an error for files that fail validation. With a checkpoint path, it shows both predictions and their score lists. Without a checkpoint, it asks for one.

**Planned.** Point the page at the checkpoint selected after the Freshness44 comparison, and display the audited class names.

## Image preprocessing

**Implemented locally.** Orientation, square padding, resize to 224×224, and ImageNet normalization. The upload path and the evaluation path use this geometry. Training adds flip and color jitter.

**Planned.** Keep that geometry unchanged once training on the audited split begins, so the app and the test metrics match.

## Model inference

**Implemented locally.** A loader rebuilds the custom CNN, ResNet18, or EfficientNet-B0 from the checkpoint metadata and runs one image.

**Planned.** Store the selected Freshness44 checkpoint outside Git and load that file in the demo.

## Classification outputs

**Implemented locally, with an unconfirmed label set.** The category head is coded for apple, banana, orange, grape, guava, jujube, pomegranate, and strawberry. The freshness head is coded for fresh and rotten.

**Planned.** Replace that category list with the audited Freshness44 vocabulary. The partial archive already shows additional categories and the duplicate-looking names `Grape` and `Grapes`.

## Evaluation and artifacts

**Planned.** Each training run writes a checkpoint, loss curves, and a summary. Evaluation writes test metrics and confusion matrices. A comparison table is produced only from those files.

**Current state.** No Freshness44 artifacts exist. Local output directories are gitignored.

## What stays out of the repository

Dataset archives, extracted images, checkpoints, virtual environments, Kaggle credentials, agent skills, and automation scripts are excluded. The running application was left untouched while this document was added.
