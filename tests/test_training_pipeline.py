"""Synthetic smoke tests for training engine components (no real Freshness44 loops)."""

import tempfile
import unittest
from pathlib import Path

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from foodguard.checkpoints import load_model_from_checkpoint, save_checkpoint
from foodguard.config import MODEL_NAMES, TrainConfig, parse_model_name
from foodguard.device import get_device
from foodguard.losses import multitask_loss
from foodguard.models import build_model
from foodguard.produce_labels import NUM_FRESHNESS, NUM_PRODUCE


class _SyntheticSet(Dataset[dict[str, torch.Tensor]]):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "image": torch.rand(3, 224, 224),
            "produce_label": torch.tensor(index % NUM_PRODUCE, dtype=torch.long),
            "freshness_label": torch.tensor(index % NUM_FRESHNESS, dtype=torch.long),
        }


def _collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "image": torch.stack([item["image"] for item in batch]),
        "produce_label": torch.stack([item["produce_label"] for item in batch]),
        "freshness_label": torch.stack([item["freshness_label"] for item in batch]),
    }


class TrainingPipelineSmokeTests(unittest.TestCase):
    def test_forward_backward_scheduler_and_checkpoint(self) -> None:
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name, pretrained=False)
                model.train()
                loader = DataLoader(_SyntheticSet(), batch_size=4, collate_fn=_collate)
                batch = next(iter(loader))
                outputs = model(batch["image"])
                self.assertEqual(outputs["produce_logits"].shape, (4, NUM_PRODUCE))
                self.assertEqual(outputs["freshness_logits"].shape, (4, NUM_FRESHNESS))
                self.assertTrue(torch.isfinite(outputs["produce_logits"]).all())

                optimizer = Adam(model.parameters(), lr=1e-3)
                scheduler = CosineAnnealingLR(optimizer, T_max=2, eta_min=1e-5)
                loss, _, _ = multitask_loss(outputs, batch["produce_label"], batch["freshness_label"])
                loss.backward()
                optimizer.step()
                scheduler.step()
                self.assertLess(scheduler.get_last_lr()[0], 1e-3)

                config = TrainConfig(model_name=parse_model_name(name))
                with tempfile.TemporaryDirectory() as temporary:
                    path = Path(temporary) / "best.pt"
                    save_checkpoint(path, model=model, config=config, device=torch.device("cpu"), epoch=1)
                    loaded, payload, load_device = load_model_from_checkpoint(path)
                    self.assertEqual(int(payload["num_produce"]), NUM_PRODUCE)
                    images = batch["image"].to(load_device)
                    replay = loaded(images)
                    self.assertEqual(replay["produce_logits"].shape, outputs["produce_logits"].shape)

    def test_loaded_model_respects_explicit_cpu_device(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        model = build_model("custom_cnn", pretrained=False)
        config = TrainConfig(model_name=parse_model_name("custom_cnn"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            save_checkpoint(path, model=model, config=config, device=torch.device("cpu"), epoch=1)
            loaded, _, load_device = load_model_from_checkpoint(path, device=torch.device("cpu"))
            self.assertEqual(load_device.type, "cpu")
            batch = torch.rand(2, 3, 224, 224)
            out = loaded(batch)
            self.assertEqual(out["produce_logits"].shape, (2, NUM_PRODUCE))

    def test_loaded_model_default_device_matches_get_device(self) -> None:
        model = build_model("custom_cnn", pretrained=False)
        config = TrainConfig(model_name=parse_model_name("custom_cnn"))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "best.pt"
            save_checkpoint(path, model=model, config=config, device=torch.device("cpu"), epoch=1)
            _, _, load_device = load_model_from_checkpoint(path)
            self.assertEqual(load_device.type, get_device().type)


if __name__ == "__main__":
    unittest.main()