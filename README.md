# FoodGuard AI

FoodGuard AI is a BINUS University Deep Learning final project. The product goal is a web application that looks at a produce photo and estimates what the item is and whether it looks fresh or spoiled.

This repository is the initial documentation baseline. It does not yet contain the application source, training code, dataset, or model weights.

## Problem statement

People who buy or sell fruit often judge freshness by eye. That judgment changes from person to person and from photo to photo. The project studies whether a convolutional neural network can give a consistent visual estimate of produce category and freshness.

The result is decision support only. A prediction does not certify that food is safe to eat.

## Objectives

1. Acquire and audit the Freshness44 dataset before fixing the label set.
2. Train and compare a custom CNN, ResNet18, and EfficientNet-B0.
3. Evaluate each classification task with standard classification metrics.
4. Serve the selected model from a Streamlit application.

## Proposed solution

A user uploads one image. The application preprocesses it and runs a PyTorch model. The intended outputs are a produce category, a freshness condition, and a confidence for each prediction.

Whether those two outputs should be two heads on a shared backbone depends on the audited Freshness44 labels. The local archive uses combined folder names such as `Apple_Fresh`, which can be split into two labels, but the archive is not yet a complete readable zip. The label scheme is therefore still a proposal.

## Main features

Planned:

- Upload a JPG, JPEG, or PNG image.
- Predict produce category and freshness.
- Show confidence scores with the uploaded image.
- Reject files that cannot be decoded.
- Compare the three candidate models before choosing one for the app.

Verified on the local working copy, and not included in this commit:

- A Streamlit page is running at http://127.0.0.1:8501.
- The upload control accepts JPG, JPEG, and PNG, with a 10 MB limit.
- The page shows two prediction areas, confidence bars, and a food-safety disclaimer.
- The local model code defines a custom CNN, ResNet18, and EfficientNet-B0.
- No Freshness44 checkpoint has been trained, and no test metrics exist.

## Dataset

The planned dataset is [Freshness44](https://www.kaggle.com/datasets/siavash93/freshness44) (`siavash93/freshness44`).

A local download is present, but Python and `unzip` cannot open it because the zip central directory is missing. Folder names seen in the readable file headers are recorded in [docs/DATASET.md](docs/DATASET.md). Image counts are not reported, because they are not established.

## Proposed models

| Model | Role |
|---|---|
| Custom CNN | Baseline trained from scratch |
| ResNet18 | ImageNet transfer learning |
| EfficientNet-B0 | ImageNet transfer learning |

Framework: PyTorch. Language: Python 3.12.

## Technology stack

| Area | Choice |
|---|---|
| Language | Python 3.12 |
| Deep learning | PyTorch, torchvision |
| Images | Pillow, OpenCV |
| Tables and plots | NumPy, Pandas, Matplotlib, Seaborn, scikit-learn |
| Application | Streamlit |
| Source control | GitHub |

The local virtual environment used for inspection is Python 3.12.16 with the CPU build of PyTorch 2.15. That environment is not part of this repository.

## Project structure

Published in this documentation baseline:

```text
README.md
.gitignore
docs/PRD.md
docs/REQUIREMENTS.md
docs/PROJECT_OVERVIEW.md
docs/DATASET.md
docs/METHODOLOGY.md
docs/ARCHITECTURE.md
docs/PROJECT_PLAN.md
docs/TEAM_CONTRIBUTIONS.md
```

The local working copy also contains application and experiment files. Those files are intentionally absent from this commit.

## Setup

Cloning this commit installs nothing, because the package source is not published yet.

On the inspected machine, the local environment was created with Python 3.12 and the dependencies declared in the local `requirements.txt`: PyTorch, torchvision, Streamlit 1.33 or newer, Pillow, OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn, and tqdm. Do not commit that virtual environment.

## How to run the Streamlit application

The running local app was started from the working copy with:

```bash
streamlit run app/streamlit_app.py
```

It is available at http://127.0.0.1:8501. The configured upload limit is 10 MB. Cloning this documentation commit does not recreate that application.

## Current status

- Documentation baseline: this commit.
- Dataset audit: not complete. The local Freshness44 file is not a valid zip yet.
- Training and evaluation: not started on Freshness44. No metrics are available.
- Application: a local prototype is running. Its coded class list is an eight-fruit proposal and has not been aligned with the observed Freshness44 folders.
- Repository owner: [GregoriusGilbert/finaldl](https://github.com/GregoriusGilbert/finaldl). Individual team assignments are not recorded yet.
- License: not selected.

## Further reading

- [Product requirements](docs/PRD.md)
- [Requirements catalogue](docs/REQUIREMENTS.md)
- [Project overview](docs/PROJECT_OVERVIEW.md)
- [Dataset](docs/DATASET.md)
- [Methodology](docs/METHODOLOGY.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Project plan](docs/PROJECT_PLAN.md)
- [Team contributions](docs/TEAM_CONTRIBUTIONS.md)
