# Freshness44 Dataset Audit

- **Audited (UTC):** 2026-12-07T06:18:02.586504+00:00
- **Validation:** PASS
- **Images:** 53616
- **Class folders:** 44
- **Produce types:** 22

## Archive verification

- ZIP: `/home/kenji/Documents/Kuliah/Semester 5/Deep Learning/Deep Learning Project (Food Guard Ai)/data/raw/freshness44/freshness44.zip`
- SHA-256: `b12d12489229f0fa9c2c34dabf48d8bea17fa45f2d94627b446c432aa60c68f5`
- `unzip -t`: passed

## Class distribution (top-level folders)

| Class folder | Produce | Freshness | Count |
|--------------|---------|-----------|------:|
| Apple_Fresh | Apple | Fresh | 3468 |
| Apple_Rotten | Apple | Rotten | 4263 |
| Banana_Fresh | Banana | Fresh | 3513 |
| Banana_Rotten | Banana | Rotten | 3605 |
| Bellpepper_Fresh | Bellpepper | Fresh | 1634 |
| Bellpepper_Rotten | Bellpepper | Rotten | 2108 |
| Bitter_Gourd_Fresh | Bitter_Gourd | Fresh | 327 |
| Bitter_Gourd_Rotten | Bitter_Gourd | Rotten | 357 |
| Carrot_Fresh | Carrot | Fresh | 605 |
| Carrot_Rotten | Carrot | Rotten | 507 |
| Cucumber_Fresh | Cucumber | Fresh | 833 |
| Cucumber_Rotten | Cucumber | Rotten | 692 |
| Grape_Fresh | Grape | Fresh | 227 |
| Grape_Rotten | Grape | Rotten | 288 |
| Grapes_Fresh | Grapes | Fresh | 200 |
| Grapes_Rotten | Grapes | Rotten | 200 |
| Guava_Fresh | Guava | Fresh | 1352 |
| Guava_Rotten | Guava | Rotten | 1329 |
| Jujube_Fresh | Jujube | Fresh | 200 |
| Jujube_Rotten | Jujube | Rotten | 200 |
| Kaki_Fresh | Kaki | Fresh | 545 |
| Kaki_Rotten | Kaki | Rotten | 340 |
| Lime_Fresh | Lime | Fresh | 1094 |
| Lime_Rotten | Lime | Rotten | 1085 |
| Mango_Fresh | Mango | Fresh | 389 |
| Mango_Rotten | Mango | Rotten | 593 |
| Orange_Fresh | Orange | Fresh | 3164 |
| Orange_Rotten | Orange | Rotten | 3443 |
| Papaya_Fresh | Papaya | Fresh | 130 |
| Papaya_Rotten | Papaya | Rotten | 413 |
| Peach_Fresh | Peach | Fresh | 425 |
| Peach_Rotten | Peach | Rotten | 584 |
| Pear_Fresh | Pear | Fresh | 504 |
| Pear_Rotten | Pear | Rotten | 100 |
| Pomegranate_Fresh | Pomegranate | Fresh | 6140 |
| Pomegranate_Rotten | Pomegranate | Rotten | 1387 |
| Potato_Fresh | Potato | Fresh | 602 |
| Potato_Rotten | Potato | Rotten | 562 |
| Strawberry_Fresh | Strawberry | Fresh | 803 |
| Strawberry_Rotten | Strawberry | Rotten | 795 |
| Tomato_Fresh | Tomato | Fresh | 1905 |
| Tomato_Rotten | Tomato | Rotten | 2504 |
| Watermelon_Fresh | Watermelon | Fresh | 51 |
| Watermelon_Rotten | Watermelon | Rotten | 150 |

## Quality

- Corrupted: 0
- Exact duplicate extras: 2 (2 groups)
- PHASH collision groups: 4164

## Multi-task feasibility (folder-derived labels)

- Fruit classification: **True** (22 produce names)
- Freshness classification: **True**
- Multi-task (folder names): **True**

## Leakage

- 2 exact-duplicate images across 2 SHA-256 groups; assign duplicates to a single split via hash grouping.
- 4164 perceptual-hash collision groups (max 479 images/group); review for augmented/near-duplicate leakage before splitting.
- 1864 basenames appear in multiple class folders (possible duplicates or repeated captures).

Group by SHA-256 hash (and review phash/basename clusters) before stratified split on (produce, freshness); use sklearn GroupShuffleSplit or manual hash buckets; fixed seed; typical 70/15/15 or 80/10/10.

## Warnings

- Possible vegetable classes: ['Peach_Fresh', 'Potato_Rotten', 'Peach_Rotten', 'Carrot_Rotten', 'Pear_Rotten', 'Bellpepper_Fresh', 'Cucumber_Fresh', 'Potato_Fresh', 'Pear_Fresh', 'Bellpepper_Rotten', 'Carrot_Fresh', 'Tomato_Fresh', 'Tomato_Rotten', 'Cucumber_Rotten']
