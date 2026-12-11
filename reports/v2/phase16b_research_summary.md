# Phase 16B — Research summary

**Date:** 2026-12-11  
**Mode:** Research and planning. No download, training, or V1 edit.  
**External pages checked:** 2026-12-11.

Skills used: evidence-based-work, architecture-design, plain-language-docs.

---

## 1. Taxonomy

`phase16b_approved_taxonomy.csv` has 50 unique names: 20 tropical fruits, 15 international fruits, 15 vegetables. All 21 V1 classes remain. The Phase 16A CSV was not edited.

| Change | Result |
| --- | --- |
| Kaki | Persimmon. Alias Kaki. |
| Cantaloupe Indonesian name | Melon jingga. English name unchanged. |
| Underscores | Spaces: Bell Pepper, Bitter Gourd, Dragon Fruit, Passion Fruit, Sweet Potato. |
| Jujube | Explicitly bidara / *Ziziphus*, not date fruit. |

Unresolved, and left unchanged on purpose:

- Orange still includes mandarin.
- Peach still includes the visual range of nectarine, but nectarine is not its own class.
- Banana does not include a separate plantain class.
- Dragon Fruit is one pitaya class. Fruits-360 only names Pitahaya Red.
- Tomato stays a culinary vegetable.

---

## 2. Sources

| Result | Count | Meaning |
| --- | --- | --- |
| Classes with a verified candidate source | 46 | 21 local Freshness44 classes, 23 Fruits-360 names, Broccoli in Open Images, and a CC BY 4.0 Jackfruit Kaggle page |
| Classes with no verified acquirable source | 4 | Durian and Soursop are described in a paper without a verified download. Lettuce and Spinach had no class-specific dataset. |
| Classes with a verified path to 1,000 usable images | 0 | Usable requires decode, de-duplication, a 224-pixel side, and a cleared license. That full filter was not measured. |
| Classes with at least 1,500 local eligible files | 10 | Closest verified pool. Near-duplicate loss is still unmeasured. |
| Classes with at least 1,000 local eligible files | 13 | Same caveat. |

The 13 local classes at or above 1,000 eligible files are Apple, Banana, Bell Pepper, Carrot, Cucumber, Guava, Lime, Orange, Peach, Pomegranate, Potato, Strawberry, and Tomato.

---

## 3. License and access risks

| Risk | Evidence |
| --- | --- |
| ShareAlike | Freshness44 and current Fruits-360 are CC BY-SA 4.0. A redistributed mixture may have to stay ShareAlike. |
| Per-image rights | Open Images and COCO say the image copyright is not a single dataset license. |
| Non-commercial / no derivatives | FruitVision is CC BY-NC-ND 4.0. It was not accepted for ingestion. |
| Missing dataset license | Fruit-306 and Ubaya-IFDS3000 do not document an image license in the pages read. |
| Studio and tiny images | Fruits-360 100×100 turntable frames fail the proposed quality gate. |
| Account gates | Kaggle downloads need an account. GitHub Fruits-360 and public COCO downloads do not. |
| Row mismatch | The Hugging Face fruit-annotation card says 19 classes and 30 images each, while the viewer shows 1,734 rows. Do not use the set until that is checked. |

---

## 4. Freshness

All 21 V1 classes reuse explicit Freshness44 folder labels.

None of the 29 new classes has a verified explicit Fresh / Rotten source. Freshness stays null. FruitVision’s Fresh and Rotten labels cover only apple, banana, mango, grape, and orange, and its license blocks adaptation.

---

## 5. Open set

| Group | Status |
| --- | --- |
| OOD-A | Species names in Fruits-360 are verified and were split into train/validation versus test. Real-world supply is not verified. |
| OOD-B | COCO 2017 is a feasible source after a per-image license filter and a produce-box exclusion. |
| OOD-C | No external dataset was needed. Defects must come from donors that are not the known-class or OOD test sets. |

---

## 6. Acquisition recommendation

Reuse local Freshness44. Add external images only through source adapters that record the license and the hash. Reject files under 224 pixels, exact duplicates, and near duplicates. Keep two separate 1,280-d float16 embedding files, one for ImageNet EfficientNet-B0 and one for the V1 backbone. Keep a reference subset of at most 20 images per class when the license allows it. Delete temporary downloads only after both embedding jobs and a visual check succeed.

Details: `phase16b_acquisition_architecture.md`.

---

## 7. Short classes

Difficult under the planning rule: Bitter Gourd, Durian, Jackfruit, Jujube, Lettuce, Papaya, Pear, Soursop, Spinach, Watermelon.

Do not pad these with copies. Keep them, report the real usable count, and let a later decision defer a class if it stays too small.

---

## 8. Files created

| File | Role |
| --- | --- |
| `reports/v2/phase16b_approved_taxonomy.csv` | Cleaned 50-class names |
| `reports/v2/phase16b_dataset_source_catalog.csv` | Source evidence and licenses |
| `reports/v2/phase16b_class_source_matrix.csv` | One row per class |
| `reports/v2/phase16b_ood_source_plan.md` | OOD-A, OOD-B, and OOD-C |
| `reports/v2/phase16b_freshness_source_plan.csv` | Freshness coverage |
| `reports/v2/phase16b_acquisition_architecture.md` | Collector design |
| `reports/v2/phase16b_data_feasibility_report.md` | Target realism |
| `reports/v2/phase16b_research_summary.md` | This summary |

`docs/DEVELOPMENT_STATUS.md` gains a Phase 16B section. Phase 16A files and V1 data were not modified.

---

## 9. Unresolved decisions

1. Whether a class below 1,000 usable images stays in V2 or is deferred.
2. Whether the training mixture can legally be shared under CC BY-SA when some later images are CC BY only.
3. The public download and image license for Ubaya-IFDS3000.
4. The dataset license and per-class counts for Fruit-306.
5. A real-world source for lettuce, spinach, durian, soursop, and jackfruit.
6. Whether any higher-resolution Fruits-360 branch exists. Only the 100×100 README was verified.
7. The final numeric floor for OOD-A and OOD-B after license filtering.

Phase 17, the automated collector, does not start until you approve it.
