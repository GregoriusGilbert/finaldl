"""Dataset discovery, stratified splits, and image transforms."""

import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from foodguard.config import (
    FRESHNESS_ALIASES,
    FRESHNESS_CLASSES,
    FRUIT_ALIASES,
    FRUIT_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PAD_COLOR,
    SPLIT_NAMES,
    SUPPORTED_EXTENSIONS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from foodguard.validate import image_file_is_readable

Sample = dict[str, str]


class SquarePad:
    """Pad to a square so the later resize keeps the whole fruit in frame."""

    def __init__(self, fill: tuple[int, int, int] = PAD_COLOR) -> None:
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        if width == height:
            return image
        canvas = Image.new("RGB", (side, side), self.fill)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return canvas


def build_transforms(
    split: str,
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Train and eval share the same geometry. Only train applies flip and color jitter."""
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unknown split '{split}'.")
    steps: list[object] = [SquarePad(), transforms.Resize((image_size, image_size))]
    if split == "train":
        steps.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
            ]
        )
    steps.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(steps)


def _normalize_name(name: str) -> str:
    return "_".join(name.strip().lower().replace("-", " ").replace("_", " ").split())


def canonicalize_fruit(name: str) -> str | None:
    token = _normalize_name(name).replace("_", "")
    return FRUIT_ALIASES.get(token)


def canonicalize_freshness(name: str) -> str | None:
    token = _normalize_name(name).replace("_", "")
    return FRESHNESS_ALIASES.get(token)


def _pair_labels(left: str, right: str) -> tuple[str, str] | None:
    left_fruit = canonicalize_fruit(left)
    right_fruit = canonicalize_fruit(right)
    left_fresh = canonicalize_freshness(left)
    right_fresh = canonicalize_freshness(right)
    if left_fruit is not None and right_fresh is not None:
        return left_fruit, right_fresh
    if left_fresh is not None and right_fruit is not None:
        return right_fruit, left_fresh
    return None


def parse_combined_folder(name: str) -> tuple[str, str] | None:
    """Read labels from names such as fresh_apple, apple-rotten, or rottenbanana."""
    token = _normalize_name(name)
    parts = token.split("_")
    if len(parts) == 2:
        return _pair_labels(parts[0], parts[1])
    if len(parts) != 1:
        return None
    aliases = sorted(FRESHNESS_ALIASES, key=len, reverse=True)
    for freshness_name in aliases:
        if token.startswith(freshness_name) and len(token) > len(freshness_name):
            fruit = canonicalize_fruit(token[len(freshness_name) :])
            if fruit is not None:
                return fruit, FRESHNESS_ALIASES[freshness_name]
        if token.endswith(freshness_name) and len(token) > len(freshness_name):
            fruit = canonicalize_fruit(token[: -len(freshness_name)])
            if fruit is not None:
                return fruit, FRESHNESS_ALIASES[freshness_name]
    return None


def _image_files(folder: Path) -> list[Path]:
    files = [
        path
        for path in folder.rglob("*")
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files)


def discover_samples(data_dir: Path) -> tuple[list[Sample], list[str]]:
    """Find labeled images in nested fruit/freshness folders or combined folder names."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory '{root}' does not exist. "
            "Create data/raw/apple/fresh and data/raw/apple/rotten, then add JPG or PNG images."
        )

    samples: list[Sample] = []
    notes: list[str] = []
    seen: set[str] = set()
    children = sorted(path for path in root.iterdir() if path.is_dir() and not path.name.startswith("."))
    if not children:
        raise FileNotFoundError(_layout_message(root))

    for child in children:
        fruit = canonicalize_fruit(child.name)
        if fruit is not None:
            _add_nested_fruit(root, child, fruit, samples, seen, notes)
            continue
        parsed = parse_combined_folder(child.name)
        if parsed is None:
            notes.append(f"Ignored folder '{child.name}' because it is not a fruit or freshness label.")
            continue
        fruit_name, freshness = parsed
        _add_images(root, child, fruit_name, freshness, samples, seen)

    if not samples:
        raise FileNotFoundError(_layout_message(root))
    samples.sort(key=lambda sample: sample["path"])
    return samples, notes


def _add_nested_fruit(
    root: Path,
    fruit_dir: Path,
    fruit: str,
    samples: list[Sample],
    seen: set[str],
    notes: list[str],
) -> None:
    found = 0
    for fresh_dir in sorted(path for path in fruit_dir.iterdir() if path.is_dir()):
        freshness = canonicalize_freshness(fresh_dir.name)
        if freshness is None:
            notes.append(f"Ignored folder '{fruit_dir.name}/{fresh_dir.name}'.")
            continue
        found += _add_images(root, fresh_dir, fruit, freshness, samples, seen)
    loose = [
        path
        for path in fruit_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if loose:
        notes.append(
            f"Ignored {len(loose)} image(s) directly inside '{fruit_dir.name}'. "
            "Place them in a fresh or rotten subfolder."
        )
    if found == 0:
        notes.append(f"Folder '{fruit_dir.name}' has no fresh or rotten images.")


def _add_images(
    root: Path,
    folder: Path,
    fruit: str,
    freshness: str,
    samples: list[Sample],
    seen: set[str],
) -> int:
    added = 0
    for image_path in _image_files(folder):
        relative = image_path.relative_to(root).as_posix()
        if relative in seen:
            continue
        seen.add(relative)
        samples.append({"path": relative, "fruit": fruit, "freshness": freshness})
        added += 1
    return added


def _layout_message(root: Path) -> str:
    return (
        f"No labeled fruit images were found in '{root}'. Use either layout:\n"
        "  data/raw/apple/fresh/photo.jpg\n"
        "  data/raw/apple/rotten/photo.jpg\n"
        "or:\n"
        "  data/raw/fresh_apple/photo.jpg\n"
        "  data/raw/rotten_apple/photo.jpg\n"
        "Fruits: " + ", ".join(FRUIT_CLASSES) + ".\n"
        "Freshness folders: fresh or rotten. The names stale and spoiled are read as rotten."
    )


def split_counts(
    count: int,
    ratios: tuple[float, float, float] = (TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
) -> tuple[int, int, int]:
    """Largest-remainder split that keeps train, validation, and test non-empty."""
    if count < 3:
        raise ValueError("At least 3 images are required in each fruit and freshness pair.")
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.")
    raw = [count * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw]
    leftover = count - sum(counts)
    order = sorted(
        range(3),
        key=lambda index: (raw[index] - math.floor(raw[index]), ratios[index]),
        reverse=True,
    )
    for index in order[:leftover]:
        counts[index] += 1
    for index in (1, 2):
        if counts[index] == 0:
            donor = max(range(3), key=lambda item: (counts[item], -item))
            if counts[donor] <= 1:
                raise ValueError("Not enough images to fill train, validation, and test.")
            counts[donor] -= 1
            counts[index] += 1
    if counts[0] <= 0 or sum(counts) != count:
        raise AssertionError("Split counts do not add up to the group size.")
    return counts[0], counts[1], counts[2]


def stratify_split(samples: list[Sample], seed: int) -> dict[str, list[Sample]]:
    """Split each fruit × freshness pair as close as possible to 70/15/15."""
    groups: dict[tuple[str, str], list[Sample]] = {}
    for sample in samples:
        groups.setdefault((sample["fruit"], sample["freshness"]), []).append(sample)

    rng = random.Random(seed)
    splits: dict[str, list[Sample]] = {name: [] for name in SPLIT_NAMES}
    for key in sorted(groups):
        items = list(groups[key])
        rng.shuffle(items)
        train_count, val_count, _test_count = split_counts(len(items))
        splits["train"].extend(items[:train_count])
        splits["val"].extend(items[train_count : train_count + val_count])
        splits["test"].extend(items[train_count + val_count :])
    for name in SPLIT_NAMES:
        rng.shuffle(splits[name])
    return splits


def assert_label_coverage(samples: list[Sample]) -> None:
    counts = Counter((sample["fruit"], sample["freshness"]) for sample in samples)
    missing: list[str] = []
    for fruit in FRUIT_CLASSES:
        for freshness in FRESHNESS_CLASSES:
            found = counts[(fruit, freshness)]
            if found < 3:
                missing.append(f"  {fruit}/{freshness}: {found}")
    if missing:
        details = "\n".join(missing)
        raise ValueError(
            "Each fruit and freshness pair needs at least 3 images "
            "so the 70/15/15 split can fill train, validation, and test:\n"
            f"{details}"
        )


def filter_readable(samples: list[Sample], data_dir: Path) -> tuple[list[Sample], list[str]]:
    kept: list[Sample] = []
    rejected: list[str] = []
    root = Path(data_dir)
    for sample in samples:
        path = root / sample["path"]
        readable, reason = image_file_is_readable(path)
        if readable:
            kept.append(sample)
        else:
            rejected.append(f"{sample['path']}: {reason}")
    return kept, rejected


def count_table(samples: list[Sample]) -> str:
    counts = Counter((sample["fruit"], sample["freshness"]) for sample in samples)
    fruits = list(FRUIT_CLASSES)
    extra = sorted({sample["fruit"] for sample in samples} - set(fruits))
    lines = [f"{'fruit':<14}{'fresh':>8}{'rotten':>8}{'total':>8}"]
    for fruit in fruits + extra:
        fresh = counts[(fruit, "fresh")]
        rotten = counts[(fruit, "rotten")]
        lines.append(f"{fruit:<14}{fresh:>8}{rotten:>8}{fresh + rotten:>8}")
    lines.append(f"{'all':<14}{'':>8}{'':>8}{len(samples):>8}")
    return "\n".join(lines)


def save_split(
    path: Path,
    data_dir: Path,
    seed: int,
    splits: dict[str, list[Sample]],
    rejected: list[str],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "data_dir": str(data_dir),
        "fruit_classes": list(FRUIT_CLASSES),
        "freshness_classes": list(FRESHNESS_CLASSES),
        "sizes": {name: len(splits[name]) for name in SPLIT_NAMES},
        "rejected": rejected,
        "samples": splits,
    }
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    counts_path = destination.with_name("class_counts.csv")
    rows = ["split,fruit,freshness,count"]
    for split_name in SPLIT_NAMES:
        counts = Counter((sample["fruit"], sample["freshness"]) for sample in splits[split_name])
        for fruit in FRUIT_CLASSES:
            for freshness in FRESHNESS_CLASSES:
                rows.append(f"{split_name},{fruit},{freshness},{counts[(fruit, freshness)]}")
    counts_path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def load_split(path: Path) -> dict[str, object]:
    split_path = Path(path)
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file '{split_path}' was not found. Run python -m foodguard.prepare.")
    payload = json.loads(split_path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, dict) or any(name not in samples for name in SPLIT_NAMES):
        raise ValueError(f"Split file '{split_path}' is missing train, val, or test samples.")
    return payload


def create_split(data_dir: Path, split_path: Path, seed: int, *, check_images: bool, force: bool) -> dict[str, object]:
    destination = Path(split_path)
    if destination.exists() and not force:
        raise FileExistsError(
            f"Split file '{destination}' already exists. Reuse it so every model sees the same test set, "
            "or pass --force to create a new one."
        )
    samples, notes = discover_samples(data_dir)
    rejected: list[str] = []
    if check_images:
        samples, rejected = filter_readable(samples, data_dir)
    assert_label_coverage(samples)
    splits = stratify_split(samples, seed)
    save_split(destination, Path(data_dir), seed, splits, rejected)
    return {
        "split_path": destination,
        "notes": notes,
        "rejected": rejected,
        "table": count_table(samples),
        "sizes": {name: len(splits[name]) for name in SPLIT_NAMES},
    }


class FruitDataset(Dataset[tuple[Tensor, int, int]]):
    def __init__(self, data_dir: Path, samples: list[Sample], transform: transforms.Compose) -> None:
        self.data_dir = Path(data_dir)
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int, int]:
        sample = self.samples[index]
        path = self.data_dir / sample["path"]
        try:
            with Image.open(path) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                tensor = self.transform(rgb)
        except (UnidentifiedImageError, OSError) as exc:
            raise OSError(f"Could not read '{path}'.") from exc
        fruit_index = FRUIT_CLASSES.index(sample["fruit"])
        freshness_index = FRESHNESS_CLASSES.index(sample["freshness"])
        return tensor, fruit_index, freshness_index


def make_loader(
    dataset: Dataset[tuple[Tensor, int, int]],
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader[tuple[Tensor, int, int]]:
    generator = torch.Generator()
    generator.manual_seed(seed)

    def seed_worker(worker_id: int) -> None:
        worker_seed = (torch.initial_seed() + worker_id) % 2**32
        random.seed(worker_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
        worker_init_fn=seed_worker,
    )
