# Phase 16B — Open-set source plan

**Date:** 2026-12-11  
**Mode:** Planning only. No images were downloaded.  
**Access date for external pages:** 2026-12-11.

Fresh / Rotten is not an open-set class. Quality rejection is not semantic OOD. Images of the 50 known classes are not unknown examples.

---

## 1. Three groups

| Group | Meaning | May share images with the 50 classes? |
| --- | --- | --- |
| OOD-A | Real produce species that are not in the approved taxonomy | No |
| OOD-B | Objects that are not produce | No |
| OOD-C | Low-quality or unreadable images | No, and not as unknown species |

Final OOD-A test species stay out of OOD-A training and validation. Exact and near duplicates stay in one split only.

---

## 2. OOD-A — unseen produce

### Species that must not be used as unknown

These are in the approved 50, or they are too close to a class V1 refused to split:

| Do not use as OOD | Reason |
| --- | --- |
| Any of the 50 canonical classes | Known class |
| Nectarine | Peach was not split |
| Clementine, mandarin, tangerine | Orange was not split |
| Plantain | Banana was not split |
| Dates (`Phoenix dactylifera`) | This is not jujube, but it is easy to misfile. Keep it only in a reviewed OOD-A test bucket, never inside Jujube |

### Candidate species

Fruits-360 version 2026.10.27.0 names these folders, and they are not FoodGuard classes. Presence is verified in the README. Per-class counts for that release are not documented. Images are 100×100 turntable frames, so they are a weak visual test unless a higher-resolution source is found later.

| Split role | Species | Why it is outside the 50 |
| --- | --- | --- |
| Train / validation only | Cauliflower, beetroot, corn, fig, ginger, mulberry, physalis, quince, redcurrant | Named in the Fruits-360 README. Not in the taxonomy. |
| Test only | Apricot, blackberry, grapefruit, huckleberry, pomelo, tamarillo | Same README. Held out from the rows above. |
| Hard near-OOD, validation only | Melon Piel de Sapo | Not cantaloupe, but visually close. Do not put it in the easy test set. |
| Test only, after a species check | Dates | Not jujube. A reviewer must confirm the folder is date fruit before use. |

Open Images and Wikimedia Commons can add real-world photographs later. That pass did not verify per-class counts. Each Commons or Open Images file still needs its own license check.

### Target size

No count was verified for these hold-out species. Phase 16A suggested 500–2,000 images per OOD bucket. That number is a planning target, not a measured supply. The 100×100 Fruits-360 frames should not be treated as meeting it.

---

## 3. OOD-B — non-produce

### Verified source

COCO 2017 is the primary candidate.

| Fact | Evidence |
| --- | --- |
| Page | https://cocodataset.org/dataset/termsofuse.htm and the download page |
| Annotations | CC BY 4.0, owned by the COCO Consortium |
| Images | COCO does not own the copyright. Use must follow Flickr terms. Each image has a license id. |
| Download sizes on the official page | 2017 train about 118K images, val about 5K, test about 41K |
| Useful object types | Person, animal, vehicle, electronics, furniture, bottle, bowl, knife, spoon, and similar non-produce labels |
| Authentication | Not required for the public download |

### Rules

- Keep only images whose annotation does not contain a FoodGuard produce class.
- A kitchen photo that also shows an apple is not a clean non-produce example.
- Do not cache an image unless its own license allows the intended use.
- Split by COCO image id so the same photo cannot land in both validation and test.
- Roboflow Universe was not cleared. A project with no displayed license is all rights reserved.

Household packaging and tools that are not COCO classes have no verified source yet. Wikimedia Commons is a possible later search, not a selected dataset.

---

## 4. OOD-C — quality rejection

This bucket trains or evaluates the quality gate. It does not train the unknown-produce detector.

Allowed examples:

- Files that do not decode.
- Truncated or unreadable bytes.
- Controlled blur, severe under-exposure, severe over-exposure, or a tiny distant crop.

The source of a synthetic defect must be a donor set that is **not** part of the 50-class training images and **not** an OOD-A or OOD-B test image. Otherwise a known class is being reused as an unknown example.

No public “bad photo” dataset was verified in this pass. The first implementation can build OOD-C from rejected downloads and from donated images captured for this purpose. Do not label those images Fresh or Rotten.

---

## 5. Split and duplicate rules

1. Choose OOD-A test species before any download.
2. SHA-256 exact duplicates collapse to one record.
3. pHash near-duplicates stay in one split.
4. An image in the 50-class pool cannot be copied into OOD-A or OOD-B.
5. OOD-C donors cannot be the final OOD-A or OOD-B test images.

---

## 6. Feasibility

| Group | Feasibility | Reason |
| --- | --- | --- |
| OOD-A | Uncertain | Species names are verified in Fruits-360. Image size and diversity are poor. Real-world counts are not verified. |
| OOD-B | Likely, with a legal filter | COCO is public and large. Only images with a permitted license and no known produce may be kept. |
| OOD-C | Likely as a generated gate | No external corpus is required. Donor images still have to be legally usable. |

---

## 7. Not selected

| Source | Reason |
| --- | --- |
| Google Images or general web scraping | Out of scope. Many sites forbid automated collection. |
| Roboflow Universe search dumps | License is per project. None was reviewed. |
| FruitVision | Only five known fruits, and the license is CC BY-NC-ND 4.0. |
| Freshness44 | Known 21 classes only. Not OOD. |
