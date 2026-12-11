# Phase 16B — Data target feasibility

**Date:** 2026-12-11  
**Target:** 1,000 usable images for each of 50 classes.  
**Usable:** correct class, decodes, not an exact or near duplicate, shorter side at least 224 pixels, and a license that allows local caching.

Counts below are **eligible Freshness44 files** from Phase 16A. They are not yet reduced by the 4,164 pHash groups. A class can fall below 1,000 after that filter.

---

## 1. Decision rule used here

| Label | Rule |
| --- | --- |
| Likely achievable | Local eligible count is at least 1,500. |
| Uncertain | Local eligible count is 700–1,499, or an external class name is verified but the usable count is not. |
| Difficult | Local eligible count is below 700, or no verified public source can currently supply a diverse set. |

This threshold is a planning rule. It is not a measured unique-image count.

---

## 2. Likely achievable (10)

Apple, Banana, Bell Pepper, Cucumber, Guava, Lime, Orange, Pomegranate, Strawberry, Tomato.

These classes already have at least 1,500 eligible local files. Pomegranate and Apple are far above the target. They should be **capped or sampled** near a common training budget so they do not dominate. Do not delete the extra V1 files.

---

## 3. Uncertain (30)

Broccoli, Cabbage, Carrot, Cantaloupe, Cherry, Coconut, Dragon Fruit, Eggplant, Garlic, Grape, Persimmon, Kiwi, Lemon, Lychee, Mango, Mangosteen, Onion, Passion Fruit, Peach, Pineapple, Plum, Potato, Rambutan, Raspberry, Salak, Starfruit, Sweet Potato, Zucchini, Avocado, Blueberry.

Two different reasons sit in this list:

| Reason | Classes |
| --- | --- |
| Local pool is above 700 and below 1,500 | Carrot (1,110), Grape (915), Persimmon (885), Mango (982), Peach (1,009), Potato (1,164) |
| External name is verified, usable count is not | The other classes in this group |

Fruits-360 version 2026.10.27.0 names most of the external classes. The README documents 200,201 images and 278 classes, but not the count of each class. Every published image in that branch is 100×100 and comes from a turntable clip. Those files fail the 224-pixel rule and are poor diversity. They are not a path to 1,000 usable images.

Open Images confirms Broccoli, Cabbage, Cantaloupe, Coconut, Lemon, Pineapple, and Zucchini as label names. Per-class counts were not on the pages checked. Each image still needs its own license.

---

## 4. Difficult (10)

| Class | Why |
| --- | --- |
| Bitter Gourd | 684 local eligible files. No extra verified source. |
| Jujube | 400 local eligible files. Do not fill the gap with Fruits-360 Dates. |
| Papaya | 543 local eligible files. |
| Pear | 604 local eligible files. |
| Watermelon | 201 local eligible files. Smallest V1 class. |
| Durian | Not in Fruits-360. A paper describes 200 studio images. Download and image license were not verified. |
| Soursop | Same paper limit as durian. |
| Jackfruit | One Kaggle set is CC BY 4.0. Its image count was not documented. Fruit-306 lists the class, but the dataset license and class count were not documented. |
| Lettuce | No class-specific public dataset was verified. |
| Spinach | No class-specific public dataset was verified. |

---

## 5. Can the project reach about 50,000 usable images?

| Pool | Verified contribution |
| --- | --- |
| Freshness44 eligible files | 53,612 across 21 classes |
| Files in classes already at or above 1,000 eligible | Enough to sample 1,000 from the 13 classes at or above 1,000, before near-duplicate removal |
| 29 new classes | No verified usable count |

**Verified:** the project already holds more than 50,000 eligible V1 files, but they cover 21 classes and are uneven.  
**Not verified:** a balanced 50 × 1,000 usable set.  
**Estimate:** after a 224-pixel gate, the new classes still need a real-world source that this pass did not prove.

---

## 6. What to do when a class stays under 1,000

1. Keep the class in the taxonomy.
2. Train with the accepted images. Do not copy or augment them just to print the number 1,000.
3. Record the usable count in the manifest.
4. Use class weights or a capped sample for the large classes.
5. Report the short class separately. Do not hide it inside a mean accuracy.
6. If a class is still below a later agreed floor, the user can defer that class. That floor is not chosen in this phase.

Freshness stays null for every new class until an explicit Fresh / Rotten source is found.

---

## 7. Counts that must not be added

- Rotated turntable frames of one fruit.
- Augmented copies, including the FruitVision augmented split.
- The same SHA-256 from two datasets.
- pHash near-duplicates.
- Images whose license was not recorded.
