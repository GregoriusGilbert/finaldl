# FoodGuard AI — Project Overview

## Background

FoodGuard AI is the BINUS University Deep Learning final project stored at https://github.com/GregoriusGilbert/finaldl. The team is building an image-classification application for produce category and visual freshness.

The repository owner recorded on GitHub is Gregorius Gilbert. Named assignments for the five contribution roles are not documented yet.

## Motivation

Freshness decisions in a market are usually made by looking at the item. Different people apply that check differently. A model that sees the same pixels can give the same estimate every time, which is useful as a second opinion for shoppers and sellers.

The estimate is still only as good as the photo. It cannot see inside the item.

## Problem definition

Given one produce image, estimate:

1. Which category the item belongs to.
2. Whether the visible condition is fresh or rotten.

Both decisions depend on the labels that actually exist in Freshness44. The original product note listed eight fruits. A partial read of the local archive shows a wider set of combined folder names, including vegetables, so the eight-fruit list is not the confirmed problem definition.

## Objectives

- Audit Freshness44 and freeze a label map.
- Train a custom CNN, ResNet18, and EfficientNet-B0 on one shared split.
- Compare them with classification metrics, size, and latency.
- Show the chosen model in a Streamlit application with confidences and a safety disclaimer.

## Proposed solution

The user uploads a photo in Streamlit. The application validates it, applies the training preprocessing, and runs a PyTorch model. The preferred model shape is a shared convolutional backbone with two classification heads, used only if each image has both a category label and a freshness label.

The incomplete archive uses names such as `Apple_Fresh`. That pattern is compatible with two labels, but training waits until the zip can be opened and the full folder list is confirmed.

## Scope

Included:

- Still-image upload.
- Category and freshness classification once the labels are audited.
- Confidence display.
- Comparison of the three candidate architectures.
- A local Streamlit demo.

Excluded:

- Video or live camera input.
- Shelf-life, nutrition, and chemical tests.
- A mobile client.
- Publishing the dataset or trained weights in Git.

## Expected outcomes

- An audited dataset note with the real classes and the split rule.
- Three trained models and a comparison written from measured results.
- A Streamlit page that loads the selected checkpoint.
- A report, demo video, and presentation after those results exist.

## Limitations

- No test metrics exist yet.
- The local Freshness44 file cannot be opened as a zip, so class counts are unknown.
- The running prototype's class list does not match the folder names seen so far.
- Visual freshness is not a food-safety guarantee.
- This documentation commit does not include the prototype source.
