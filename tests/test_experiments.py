"""Proposed experiment configs stay comparable and do not invent labels."""

import json
import tempfile
import unittest
from pathlib import Path

from foodguard.config import TrainConfig
from foodguard.experiments import load_experiment, partition_settings, validate_proposal


class ExperimentProposalTests(unittest.TestCase):
    def test_three_proposals_share_the_comparison_settings(self) -> None:
        specs = [load_experiment(name) for name in ("custom_cnn", "resnet18", "efficientnet_b0")]
        identical, varying = partition_settings(specs)
        for key in (
            "image_size",
            "batch_size",
            "optimizer",
            "weight_decay",
            "loss",
            "epochs",
            "proposed_scheduler",
            "early_stopping_patience",
            "seed",
            "dropout",
            "label_map",
            "multi_task",
        ):
            self.assertIn(key, identical)
        self.assertEqual(identical["image_size"], 224)
        self.assertEqual(identical["batch_size"], 32)
        self.assertEqual(identical["optimizer"], "adam")
        self.assertEqual(identical["weight_decay"], 1e-4)
        self.assertEqual(identical["loss"], "cross_entropy")
        self.assertEqual(identical["epochs"], 20)
        self.assertEqual(identical["proposed_scheduler"], "cosine_annealing")
        self.assertEqual(identical["early_stopping_patience"], 5)
        self.assertEqual(identical["seed"], 42)
        self.assertIsNone(identical["label_map"])
        self.assertEqual(identical["multi_task"], "enabled")
        self.assertEqual(set(varying), {"model_name", "learning_rate", "pretrained"})

    def test_learning_rate_and_pretraining_follow_the_backbone(self) -> None:
        expected_lr = {"custom_cnn": 1e-3, "resnet18": 1e-4, "efficientnet_b0": 1e-4}
        for name, learning_rate in expected_lr.items():
            with self.subTest(model=name):
                spec = load_experiment(name)
                self.assertEqual(spec["learning_rate"], learning_rate)
                self.assertEqual(spec["learning_rate"], TrainConfig(model_name=name).resolved_learning_rate())
                self.assertEqual(spec["pretrained"], name != "custom_cnn")
                self.assertEqual(spec["epochs"], TrainConfig(model_name=name).epochs)
                self.assertEqual(spec["batch_size"], TrainConfig(model_name=name).batch_size)
                self.assertEqual(spec["early_stopping_patience"], TrainConfig(model_name=name).patience)

    def test_unverified_labels_and_forced_multitask_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_proposal({"label_map": ["apple"], "multi_task": "conditional"})
        with self.assertRaises(ValueError):
            validate_proposal({"label_map": None, "multi_task": "enabled"})

    def test_audited_label_map_is_accepted_only_with_a_report_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            report = Path(temporary) / "dataset_audit.md"
            report.write_text("audit placeholder\n", encoding="utf-8")
            validate_proposal(
                {"label_map": ["apple", "banana"], "multi_task": "enabled"},
                audit_report=report,
            )
            spec_path = Path(temporary) / "custom_cnn.json"
            shared_path = Path(temporary) / "shared.json"
            shared_path.write_text(
                json.dumps(
                    {
                        "image_size": 224,
                        "batch_size": 32,
                        "optimizer": "adam",
                        "weight_decay": 0.0001,
                        "loss": "cross_entropy",
                        "epochs": 20,
                        "proposed_scheduler": "cosine_annealing",
                        "early_stopping_patience": 5,
                        "seed": 42,
                        "dropout": 0.3,
                        "fruit_loss_weight": 1.0,
                        "freshness_loss_weight": 1.0,
                        "label_map": ["apple"],
                        "multi_task": "enabled",
                    }
                ),
                encoding="utf-8",
            )
            spec_path.write_text(
                json.dumps({"model_name": "custom_cnn", "learning_rate": 0.001, "pretrained": False}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_experiment("custom_cnn", config_dir=Path(temporary))
            loaded = load_experiment("custom_cnn", config_dir=Path(temporary), audit_report=report)
        self.assertEqual(loaded["label_map"], ["apple"])
        self.assertEqual(loaded["multi_task"], "enabled")

    def test_specs_with_different_seeds_are_not_reported_as_shared(self) -> None:
        identical, varying = partition_settings(
            [
                {"seed": 1, "optimizer": "adam"},
                {"seed": 2, "optimizer": "adam"},
            ]
        )
        self.assertEqual(identical, {"optimizer": "adam"})
        self.assertEqual(varying, {"seed": [1, 2]})


if __name__ == "__main__":
    unittest.main()
