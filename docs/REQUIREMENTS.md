# FoodGuard AI — Requirements Catalogue

Status values: **Planned**, **Implemented locally** (present in the working copy, not in the documentation commit), or **Not started**.

## Functional requirements

| ID | Statement | Status |
|---|---|---|
| FR-001 | The user can upload one image through the web interface. | Implemented locally |
| FR-002 | Supported upload types are JPG, JPEG, and PNG. | Implemented locally |
| FR-003 | Files larger than 10 MB are rejected. | Implemented locally |
| FR-004 | Empty, undecodable, and very small images are rejected with a readable error. | Implemented locally |
| FR-005 | The application predicts one produce category from the audited label set. | Planned |
| FR-006 | The application predicts one freshness condition from the audited label set. | Planned |
| FR-007 | Each prediction shows a confidence score. | Implemented locally when a checkpoint is loaded |
| FR-008 | The result view shows the uploaded image, both predictions, and both confidences. | Implemented locally when a checkpoint is loaded |
| FR-009 | If no checkpoint is loaded, the page does not invent a prediction. | Implemented locally |
| FR-010 | A food-safety disclaimer is visible on the page. | Implemented locally |

## Non-functional requirements

| ID | Statement | Status |
|---|---|---|
| NFR-001 | The page remains readable on a desktop window and a phone-width window. | Implemented locally for the current prototype layout |
| NFR-002 | Training and inference use the same image geometry. | Implemented locally in the prototype pipeline; not yet run on Freshness44 |
| NFR-003 | Experiments share one stratified split file. | Planned for the audited dataset |
| NFR-004 | A single-image prediction does not require a batch training job. | Implemented locally |
| NFR-005 | Credentials, dataset images, and checkpoints are not stored in Git. | Required for every commit |

## Technical requirements

| ID | Statement | Status |
|---|---|---|
| TR-001 | Python 3.12. | Verified locally as Python 3.12.16 |
| TR-002 | PyTorch is the training and inference framework. | Implemented locally. The inspected environment has the CPU build of PyTorch 2.15. |
| TR-003 | Streamlit is the application server. | Implemented locally |
| TR-004 | Image checks use Pillow and OpenCV. | Implemented locally |
| TR-005 | Metrics use scikit-learn, with plots in Matplotlib and Seaborn. | Implemented locally; no Freshness44 report has been produced |

## Dataset requirements

| ID | Statement | Status |
|---|---|---|
| DS-001 | Use Freshness44 from Kaggle, dataset id `siavash93/freshness44`. | Download started locally. The file is not a complete zip. |
| DS-002 | Confirm the dataset license before redistribution or a public demo that includes images. | Not started |
| DS-003 | Record the real folder names and parse rules for category and freshness. | Not complete. A partial header scan is noted in DATASET.md. |
| DS-004 | Count images per class only after the archive opens successfully. | Not started |
| DS-005 | Reject corrupt images and record their paths. | Planned |
| DS-006 | Detect duplicate file names and duplicate image bytes. | Planned |
| DS-007 | Create one 70/15/15 split, stratified by the final label key, and reuse it for every model. | Planned |

## Model requirements

| ID | Statement | Status |
|---|---|---|
| ML-001 | Implement a custom CNN baseline. | Implemented locally; not trained on Freshness44 |
| ML-002 | Implement ResNet18 with ImageNet initialization. | Implemented locally; not trained on Freshness44 |
| ML-003 | Implement EfficientNet-B0 with ImageNet initialization. | Implemented locally; not trained on Freshness44 |
| ML-004 | Use Adam and cross-entropy. | Implemented locally |
| ML-005 | If the audit supports two labels per image, train both heads with a weighted sum of cross-entropy losses. | Proposed. The local code does this for a fixed eight-fruit list that is not the audited label set. |
| ML-006 | If the audit does not support two labels, document that limit and do not invent a second task. | Required before training |
| ML-007 | Select checkpoints by validation performance, then compare test metrics, parameter count, and single-image latency. | Planned |
| ML-008 | Do not publish unverified accuracy numbers. | Required |

## Application requirements

| ID | Statement | Status |
|---|---|---|
| APP-001 | Run the interface with Streamlit. | Implemented locally at http://127.0.0.1:8501 |
| APP-002 | Cap uploads at 10 MB. | Implemented locally |
| APP-003 | Load the selected checkpoint from disk. | Implemented locally; no project checkpoint is available |
| APP-004 | Show category, freshness, confidences, and the disclaimer together. | Implemented locally |
| APP-005 | Align the class names in the app with the audited dataset before the demo. | Not started |

## Evaluation requirements

| ID | Statement | Status |
|---|---|---|
| EV-001 | Report accuracy, precision, recall, and F1 for each task. | Planned |
| EV-002 | Save a confusion matrix for each task. | Planned |
| EV-003 | Record training and validation loss, training duration, parameter count, and inference time. | Planned |
| EV-004 | Compare the three models in one table after all three have been evaluated on the same test split. | Not started |

## Academic requirements

| ID | Statement | Status |
|---|---|---|
| AC-001 | The work is the BINUS University Deep Learning final project. | In progress |
| AC-002 | The repository is https://github.com/GregoriusGilbert/finaldl. | Established |
| AC-003 | Team contribution records stay factual and are updated by the team. | Template only |
| AC-004 | Final submission still includes the research report, demo video, and presentation after the experiments. | Not started |
