# Phase 17B — Source verification

**Date:** 2026-12-11  
**Scope:** Apple, Dragon Fruit, and Jackfruit only. This is not approval for the other 47 classes.

A source was used only when the official record gave a source URL, a license id, a license URL, attribution, and an explicit yes or no for commercial use, derivatives, redistribution, and local copies. Unknown stayed blocked. CC BY and CC BY-SA are stored as different license ids and were not merged into one redistributable set.

Local copy permission is taken from the license grant to reproduce the work, not from the fact that a page is public.

---

## 1. Apple — used

| Field | Evidence |
| --- | --- |
| Source | Freshness44, creator Siavash93 |
| URL | https://www.kaggle.com/datasets/siavash93/freshness44 |
| License id | CC BY-SA 4.0 |
| License URL | https://creativecommons.org/licenses/by-sa/4.0/legalcode |
| Checked | 2026-12-11, Kaggle dataset metadata API field `licenseName` |
| Attribution | Freshness44 by Siavash93, dataset URL, CC BY-SA 4.0 |
| Commercial use | Allowed by CC BY-SA 4.0 |
| Derivatives | Allowed. ShareAlike applies if an adaptation is shared |
| Redistribution | Allowed under the same ShareAlike and attribution terms |
| Local copy | Allowed as reproduction. Files were read from `data/raw/freshness44/` and copied into `data/v2/`. V1 files were not edited |
| Labels | Folder names `Apple_Fresh` and `Apple_Rotten` are the explicit Fresh/Rotten labels |

Kaggle describes this dataset as a merge of five earlier sets and publishes one license for the merged dataset. It does not publish a separate license for each file. That limit is recorded on every Apple row. Upstream files were not re-downloaded.

1,244 of the 7,731 eligible Apple files are below 224 pixels on at least one side. They were not upscaled and were not copied.

---

## 2. Dragon Fruit — used

| Field | Evidence |
| --- | --- |
| Source | Dragon Fruit Maturity Detection and Quality Grading Dataset |
| Publisher | Tania Khatun and coauthors, Mendeley Data V1 |
| URL | https://data.mendeley.com/datasets/2jpzbx8tm6/1 |
| DOI | 10.17632/2jpzbx8tm6.1 |
| License id | CC BY 4.0 |
| License URL | https://creativecommons.org/licenses/by/4.0/legalcode |
| Checked | 2026-12-11, DataCite `rightsIdentifier` `cc-by-4.0` |
| Attribution | Khatun et al., Mendeley Data, DOI, CC BY 4.0 |
| Commercial use | Allowed |
| Derivatives | Allowed with attribution |
| Redistribution | Allowed with attribution |
| Local copy | Allowed as reproduction |
| Access | Raw split only, 2,127 rows, from the public Hugging Face parquet that cites this DOI and is tagged `cc-by-4.0`. File size 315,920,809 bytes |
| Resolution | Paper and files: 800×800 JPEG. Not upscaled here |
| Class | Authors describe white-fleshed and red-fleshed dragon fruit / pitaya, including Thai Red |
| Freshness | Not used. Immature/Mature is a maturity label. Fresh/Defective in the paper was not copied into `fresh` or `rotten` |

The augmented split was not used. Those files are generated transforms and would be near-duplicates of the raw photos.

---

## 3. Jackfruit — used, with a limit

| Field | Evidence |
| --- | --- |
| Source | Jackfruit Fruit Shapes Set1 |
| Publisher | Sridhar Gutam |
| URL | https://www.kaggle.com/datasets/sridhargutam/jackfruit-fruit-shapes-set1 |
| License id | CC BY 4.0 |
| License URL | https://creativecommons.org/licenses/by/4.0/legalcode |
| Checked | 2026-12-11, Kaggle dataset metadata API |
| License text | `Attribution 4.0 International (CC BY 4.0)` |
| Attribution | Jackfruit Fruit Shapes Set1 by Sridhar Gutam, dataset URL, CC BY 4.0 |
| Commercial use | Allowed |
| Derivatives | Allowed with attribution |
| Redistribution | Allowed with attribution |
| Local copy | Allowed as reproduction |
| Access | Official Kaggle download API returned `application/zip`. No scrape |
| Class | The dataset text says the images are jackfruit, *Artocarpus heterophyllus* |
| Freshness | Not documented. Stored as null |

Kaggle publishes one license for the dataset, not a separate license per image. No per-file exception was found in the metadata.

The zip finished later at 2,510,124,202 bytes and opens cleanly (`ZipFile` OK, 935 image members). Acquisition for the pilot still used only complete JPEG members from the earlier prefix. Extra members were not extracted because the 100-image cap was already reached. The full archive remains under `data/v2/temporary/jackfruit/`.

---

## 4. Blocked sources

| Source | Why it was not used |
| --- | --- |
| Fruits-360 100×100, including Pitahaya Red | Every published frame is 100×100. That fails the 224-pixel rule. Nothing was upscaled |
| Palora yellow pitahaya (Zenodo) | The release says images were resized to 224×224, and some images came from the public web without a per-image license |
| Ubaya-IFDS3000 | The paper is CC BY 4.0. The image set has no verified public download or image license |
| Fruit-306 | The paper is CC BY 4.0. The dataset license was not documented |
| IEEE DataPort dragon fruit set | A Creative Commons Attribution line is shown, but the exact license version and open download terms were not verified. It was not downloaded |
| Dragon fruit augmented images | Generated copies of the raw photos. Excluded so the pilot is not padded with duplicates |
| Google Images and other web search | Not an official source. Not used |

---

## 5. Registry result

All three used sources were registered as `verified` with every permission flag set from the license, not left unknown. No blocked source was passed to `fetch`.
