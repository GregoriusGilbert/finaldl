"""Shared labels, image settings, and training configuration."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

FRUIT_CLASSES: tuple[str, ...] = (
    "apple",
    "banana",
    "orange",
    "grape",
    "guava",
    "jujube",
    "pomegranate",
    "strawberry",
)
FRESHNESS_CLASSES: tuple[str, ...] = ("fresh", "rotten")

FRUIT_ALIASES: dict[str, str] = {
    "apple": "apple",
    "apples": "apple",
    "banana": "banana",
    "bananas": "banana",
    "orange": "orange",
    "oranges": "orange",
    "grape": "grape",
    "grapes": "grape",
    "guava": "guava",
    "guavas": "guava",
    "jujube": "jujube",
    "jujubes": "jujube",
    "pomegranate": "pomegranate",
    "pomegranates": "pomegranate",
    "strawberry": "strawberry",
    "strawberries": "strawberry",
}
FRESHNESS_ALIASES: dict[str, str] = {
    "fresh": "fresh",
    "rotten": "rotten",
    "stale": "rotten",
    "spoiled": "rotten",
}

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
PAD_COLOR: tuple[int, int, int] = tuple(int(round(channel * 255)) for channel in IMAGENET_MEAN)

IMAGE_SIZE = 224
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SIDE = 16
MAX_PIXELS = 40_000_000
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

ModelName = Literal["custom_cnn", "resnet18", "efficientnet_b0"]
MODEL_NAMES: tuple[ModelName, ...] = ("custom_cnn", "resnet18", "efficientnet_b0")
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


def parse_model_name(name: str) -> ModelName:
    if name == "custom_cnn" or name == "resnet18" or name == "efficientnet_b0":
        return name
    expected = ", ".join(MODEL_NAMES)
    raise ValueError(f"Unknown model '{name}'. Expected one of: {expected}.")


@dataclass
class TrainConfig:
    """Settings for one training run. All three models should share the split file."""

    model_name: ModelName
    data_dir: Path = Path("data/raw")
    split_path: Path = Path("data/splits/split.json")
    manifest_dir: Path = Path("data/splits/freshness44")
    label_mapping_path: Path = Path("reports/dataset_preparation/label_mapping.json")
    output_dir: Path = Path("outputs/experiments")
    epochs: int = 20
    batch_size: int = 32
    num_workers: int = 0
    seed: int = 42
    learning_rate: float | None = None
    weight_decay: float = 1e-4
    fruit_loss_weight: float = 1.0
    freshness_loss_weight: float = 1.0
    use_manifest_splits: bool = True
    augment_train: bool = True
    dropout: float = 0.3
    pretrained: bool = True
    patience: int = 5
    image_size: int = IMAGE_SIZE

    def resolved_learning_rate(self) -> float:
        if self.learning_rate is not None:
            return self.learning_rate
        if self.model_name == "custom_cnn":
            return 1e-3
        return 1e-4

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["data_dir"] = str(self.data_dir)
        payload["split_path"] = str(self.split_path)
        payload["manifest_dir"] = str(self.manifest_dir)
        payload["label_mapping_path"] = str(self.label_mapping_path)
        payload["output_dir"] = str(self.output_dir)
        payload["use_manifest_splits"] = self.use_manifest_splits
        payload["augment_train"] = self.augment_train
        payload["resolved_learning_rate"] = self.resolved_learning_rate()
        return payload
