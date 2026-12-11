# Phase 17B — Pilot quality review

**Date:** 2026-12-11  
**Method:** Manifest counts, plus a visual look at a sample of accepted files. The sample is not all 300 images. No label was changed after this review.

---

## 1. Counts that match the manifest

| Class | Accepted | Fresh | Rotten | Freshness null | Exact duplicate rows | Near-duplicate flags | Collector rejections | Formats | Shorter side |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Apple | 100 | 54 | 46 | 0 | 0 | 7 | 0 | JPEG | 256 |
| Dragon Fruit | 100 | 0 | 0 | 100 | 7 | 1 | 0 | JPEG | 800 |
| Jackfruit | 100 | 0 | 0 | 100 | 0 | 0 | 0 | JPEG | 1,506 to 4,000 |

License-blocked rows inside these three jobs: 0. Blocked datasets were not fetched. See `phase17b_source_verification.md`.

Every accepted row has `source_id`, `license_id`, `license_url`, `attribution`, `sha256`, and `phash`. None of the 300 accepted images is below 224×224.

---

## 2. Apple — 6 images viewed

Files viewed:

- `validated/611d38b9525d77fb7090bf2317934f12fb676e4d6578c0a949acbc7b7e190d92.jpeg`
- `validated/2fc467b8e2fa820c1e3376d8451e2d9e7d03a263438ec1a1f1526855d4a82a95.jpeg`
- `validated/fb93bb6c02ee8cf1e287933a0c6c3394f6d426db7eab7253129e64f84983fcb7.jpeg`
- `validated/fcccd91fc96414c771b9846e3c5df71be274cf9c8c1012ce9e1bf3906c47df14.jpeg`
- `validated/ba34652e33196bfedcde1deacf56ccbfcf54068a2bff595b9ba2981230e82daf.jpeg`
- `validated/2994676ecd42d9e0f828409b0f48427d1a10274289fafbb426c3c1e36f5e7a72.jpeg`

What was seen: real apple photographs. The three fresh examples are outdoor fruit. The three rotten examples show dark decay and were held over a counter. No illustration, watermark, or non-apple subject was in this sample.

Review notes, not relabels:

- Accepted fresh files are concentrated on 2019-08-09 (50) and 2019-08-12 (4). Rotten files use an `IMG_20190910` burst.
- The rotten photos repeat the same hand and counter. Seven other frames from that burst were already flagged as near-duplicates and were not counted.
- All 100 accepted Apple images are 256×256. That passes the rule. It is a narrow slice of the local pool, which also contains larger files.

---

## 3. Dragon Fruit — 4 images viewed

Files viewed:

- `validated/1bdf8462f2e3102bdf256c19f3c9621a0a06b069e72e3bc2e86479aa4a96fbb5.jpeg`
- `validated/35ed595b004e86edf935cc0ca5ac6dd20bfad3261bd06d7765dbafd713dc68ac.jpeg`
- `validated/73decba33a7c6472a89d273430d8d9a565bff50057a27e4edf316997e404f3f8.jpeg`
- `validated/e1c76eb842efeb56e26232fafc9ffd5a60e643b9d00e9a06a3c4cacec43d3cdc.jpeg`

What was seen: green dragon fruit on the plant, with cactus stems. This matches pitaya and the source label `Immature Dragon Fruit`. No ripe red fruit was in the accepted set, because the 100-image cap was reached inside the immature class. Freshness stays null.

Review notes:

- Several frames contain more than one fruit and a large amount of stem.
- One viewed fruit has a damaged, open blossom end. That was not labeled rotten.
- Seven exact duplicate rows were kept as provenance and were not counted again.

---

## 4. Jackfruit — 14 images viewed

Seven of the viewed files, from 18 April, 21 April, 16 May, and 19 May 2023, show real jackfruit on the tree. Shapes include round and elongated fruit. No illustration or watermark was seen. Freshness stays null. Some frames contain two or more fruits of the same kind.

All 7 accepted files from 2023-05-01 were viewed. Three show no fruit. Four show fruit that is cropped, small, or behind a leaf. None of these files were relabeled or deleted. They still count in the 100 until a later review removes them.

| File | Source id | What was seen |
| --- | --- | --- |
| `validated/36ae69be3fb8841422d3c8154454559c68f42c4c7347e2e16fe638a8677973d4.jpeg` | `IMG_20230501_111016.jpg` | Tree bark only. No fruit |
| `validated/c89c7e8fdf13da4581b437892e1e0e969b7a90520cfea203c8b2e7df5742bfd0.jpeg` | `IMG_20230501_110321.jpg` | An insect on dry leaves. No fruit |
| `validated/21c6fc0a69f4bddad1f3242e71946a9a90dbd5f18221b2bf1e9a53836c1c5a11.jpeg` | `IMG_20230501_113517.jpg` | An orchard of trees. No fruit is visible |
| `validated/ea0a915fcffbda1dd3c7ac487857cc2c32c43528788c052a0c33a3738a824535.jpeg` | `IMG_20230501_105948.jpg` | Extreme close-up. Most of the fruit is out of frame |
| `validated/663247c773f7da5fc72c3523f80d67f1949c645af73c2f07bfdfb47a2bf4ba5b.jpeg` | `IMG_20230501_110024.jpg` | A leaf fills the frame. A small part of a jackfruit is visible |
| `validated/4fdef0063ea781f7b8022e69a0ac0003d2b945f4bfd2e8e18065f97fce05352b.jpeg` | `IMG_20230501_110125.jpg` | Bark and a bud in front. Jackfruit is in the background |
| `validated/76225a9a9c8af1abebc6ab11aa190a9e78b23da50fc25bd77c77718ea7e16ac7.jpeg` | `IMG_20230501_110201.jpg` | Small young fruit on the trunk, plus an insect. Not a clear fruit photo |

The collector accepted these because it checks decode, size, hash, and license. It does not check that the subject is the fruit.

---

## 5. What this review does not prove

The other 86 Jackfruit files were not opened. The same limit applies to the Apple and Dragon Fruit samples. Do not train on this Jackfruit set until the three files with no fruit are removed or confirmed by a second reviewer.
