# FoodGuard AI — Product Requirements Document

**Project:** BINUS University Deep Learning final project  
**Status:** Requirements baseline. Features below are marked Planned or Implemented locally.  
**Application prototype:** http://127.0.0.1:8501 (local working copy, not published in the documentation commit)

## 1. Product overview

FoodGuard AI is a web application that accepts a photo of produce and returns a visual estimate of its category and freshness, together with a confidence score for each estimate.

The published repository currently contains documentation. A local Streamlit prototype exists and is running. It has not been trained on an audited copy of Freshness44.

## 2. Problem statement

Manual visual checks of fruit freshness are subjective. Sellers and shoppers can disagree about the same item, and a quick photo review is easy to apply inconsistently.

The product should make that visual check repeatable. It must not claim to detect internal spoilage, bacteria, chemicals, or food safety.

## 3. Target users

**Primary**

- Shoppers who want a second look at produce appearance before buying or eating it.
- Sellers who want help screening items by photo.

**Secondary**

- Small grocery teams.
- Students and researchers studying image classification.

## 4. User needs

- Upload a photo without installing a model locally.
- See the predicted category, freshness, and confidence in one view.
- Understand that the result is not a safety certificate.
- Receive a clear error when the file is unusable.

## 5. Functional requirements

| ID | Requirement | Status |
|---|---|---|
| FR-001 | Accept an image upload. | Implemented locally for JPG, JPEG, and PNG. |
| FR-002 | Predict a produce category from the audited label set. | Planned. The local prototype uses eight fruit names that are not confirmed against Freshness44. |
| FR-003 | Predict a freshness condition from the audited label set. | Planned. The local prototype uses fresh and rotten. Folder names in the partial archive also use those words, but the full label set is not confirmed. |
| FR-004 | Show a confidence for each prediction. | Implemented locally in the prototype. |
| FR-005 | Show the uploaded image with both predictions. | Implemented locally in the prototype. |
| FR-006 | Reject unsupported or unreadable files. | Implemented locally. |
| FR-007 | Keep the upload at or below 10 MB. | Implemented locally in Streamlit server config and in application validation. |

Details and non-functional IDs are in [REQUIREMENTS.md](REQUIREMENTS.md).

## 6. Non-functional requirements

- The interface should remain usable on a desktop browser and a narrow phone-width window.
- Preprocessing for training and inference must use the same geometry.
- Experiments must use one shared data split.
- Inference for a single upload should complete without a separate batch job.
- Source that is later published must be readable without the dataset or checkpoints.

## 7. User workflows

1. Open the Streamlit application.
2. Upload one produce photo.
3. The application checks the file type, size, and whether the image decodes.
4. If a compatible checkpoint is loaded, the page shows the image, both predictions, and their confidences.
5. If no checkpoint is loaded, the page asks for one and does not invent a prediction.
6. The safety disclaimer stays visible.

Steps 1 through 3 and 5 through 6 were observed on the local prototype. Step 4 works only when a checkpoint file is supplied. No Freshness44 checkpoint exists.

## 8. Input and output specifications

**Input**

- One image.
- Accepted types in the local prototype: JPG, JPEG, PNG.
- Maximum size: 10 MB.
- Minimum side observed in validation: 16 pixels.

**Output**

- Predicted category and confidence.
- Predicted freshness and confidence.
- The uploaded image.
- A disclaimer that the result is not a food-safety test.

The category vocabulary must be taken from the audited dataset, not from the eight names currently hardcoded in the local prototype.

## 9. Prediction requirements

The product asks for two decisions:

1. What produce is in the photo.
2. Whether it looks fresh or rotten.

Freshness44 folder names observed in the incomplete local archive combine both ideas, for example `Apple_Fresh`. That pattern can support two labels. It is not yet proof that every class in the full dataset follows the same pattern, or that the product should cover every observed category. Several observed names are vegetables, and both `Grape` and `Grapes` appear.

Until the audit is finished, multi-task training is a proposal, not a confirmed dataset contract.

## 10. Application requirements

- Streamlit is the application framework.
- The local prototype is served at http://127.0.0.1:8501.
- The selected model must be loaded from a checkpoint. The prototype does not ship a trained Freshness44 model.
- Predictions must use the same preprocessing as evaluation.

## 11. Constraints

- Academic project for BINUS University.
- Python 3.12 and PyTorch.
- Dataset source: Freshness44 on Kaggle, subject to that dataset's license once confirmed.
- This documentation commit excludes source code, scripts, skills, data, and weights.
- The running Streamlit process must stay up while documentation is published.

## 12. Assumptions

- A completed Freshness44 download can be audited before training.
- Folder names can be parsed into category and freshness if the audit confirms a consistent pattern.
- ImageNet-pretrained ResNet18 and EfficientNet-B0 are appropriate transfer-learning baselines.
- The team will choose one checkpoint for the demo after the comparison, using accuracy and cost together.

## 13. Risks

- The local archive has no zip central directory, so training on it now would be invalid.
- The hardcoded eight-fruit list can disagree with Freshness44 and silently drop other classes.
- `Grape` and `Grapes` may be duplicate labels.
- The dataset includes items outside a narrow fruit list. The product scope may need to widen or the training set may need a filter.
- A model can look confident on a photo that does not show internal spoilage.

## 14. Out of scope

- Live camera detection.
- Shelf-life, nutrition, or chemical-contamination prediction.
- A mobile application.
- A claim that the model certifies food safety.

## 15. Acceptance criteria

The project is accepted for the course when:

- The dataset audit records the real label set, splits, and rejected files.
- All three architectures have been trained and evaluated on that split.
- The comparison is documented without invented metrics.
- The selected checkpoint is what the Streamlit app loads.
- A user can upload a supported image and see both predictions, or a clear error.
- The disclaimer remains visible.
- The published source excludes credentials, the dataset, and checkpoints.
