# FoodGuard AI — Dataset

## Source

| Field | Value |
|---|---|
| Name | Freshness44 |
| Provider | Kaggle |
| Identifier | `siavash93/freshness44` |
| URL | https://www.kaggle.com/datasets/siavash93/freshness44 |

## Acquisition

The dataset is obtained from Kaggle with the Kaggle API or the dataset download page. Credentials stay in the local Kaggle configuration and are not committed.

A file named `data/raw/freshness44/freshness44.zip` is on the project machine. A Kaggle partial marker is still beside it. `unzip` and Python's `zipfile` both reject the file because it has no end-of-central-directory record. It must be downloaded again, or the current download must finish, before any training split is built.

## License

The dataset license was not present in the local files and has not been confirmed. Images from Freshness44 should not be committed or redistributed until the Kaggle license is recorded and allows that use.

## Labels

No official class list is frozen.

A scan of local file headers inside the incomplete archive saw combined folder names. Each name puts a produce word and a condition word together, for example `Apple_Fresh` and `Apple_Rotten`. Names observed in that incomplete scan:

- Apple_Fresh, Apple_Rotten
- Banana_Fresh, Banana_Rotten
- Bellpepper_Fresh, Bellpepper_Rotten
- Bitter_Gourd_Fresh, Bitter_Gourd_Rotten
- Carrot_Fresh, Carrot_Rotten
- Cucumber_Fresh, Cucumber_Rotten
- Grape_Fresh, Grape_Rotten
- Grapes_Fresh, Grapes_Rotten
- Guava_Fresh, Guava_Rotten
- Jujube_Fresh, Jujube_Rotten
- Kaki_Fresh, Kaki_Rotten
- Lime_Fresh, Lime_Rotten
- Mango_Fresh, Mango_Rotten
- Orange_Fresh, Orange_Rotten
- Papaya_Fresh, Papaya_Rotten
- Peach_Fresh, Peach_Rotten
- Pear_Fresh, Pear_Rotten
- Pomegranate_Fresh

`Pomegranate_Rotten` was not in the readable headers. Later names may also be missing because the archive ends without a central directory. These names are an observation, not the certified label set. Image counts are omitted on purpose.

The observation does support the *possibility* of two tasks: a produce category and a fresh/rotten condition. It also shows two limits:

- The set is wider than the eight fruits hardcoded in the local prototype, and it includes vegetables.
- `Grape` and `Grapes` both appear and must not be merged until the audit says they are the same class.

## Planned audit

After a zip opens successfully:

1. List every class folder and count files by extension.
2. Parse each folder into category and freshness, and record names that do not match the pattern.
3. Decide whether vegetables stay in the product scope.
4. Decide whether `Grape` and `Grapes` stay separate.
5. Open every image. Record files that fail to decode, are smaller than 16 pixels on a side, or exceed the project's pixel limit.
6. Detect duplicate relative paths and duplicate file hashes.
7. Write the accepted label map into the dataset note before training.

## Split

The planned split is 70% train, 15% validation, and 15% test, stratified by the final category-and-freshness key. One split file is shared by the custom CNN, ResNet18, and EfficientNet-B0.

Each label key needs enough images for all three partitions. The minimum is decided after the counts exist.

## Leakage

- The same file path must appear in only one partition.
- Near-duplicate hashes are reviewed before they are allowed on both sides of the split.
- Augmentation is applied only to the training partition.
- Test images are not used to choose the checkpoint.
- The raw archive and the split stay out of Git.
