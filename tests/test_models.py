"""Forward, loss, and gradient checks for the three multi-task models."""

import math
import unittest

import torch

from foodguard.config import MODEL_NAMES
from foodguard.models import build_model, count_parameters, multitask_loss
from foodguard.produce_labels import NUM_FRESHNESS, NUM_PRODUCE


class ModelTests(unittest.TestCase):
    def test_uniform_logits_match_weighted_cross_entropy(self) -> None:
        total, fruit_loss, freshness_loss = multitask_loss(
            {
                "produce_logits": torch.zeros(1, NUM_PRODUCE),
                "freshness_logits": torch.zeros(1, NUM_FRESHNESS),
            },
            torch.tensor([3]),
            torch.tensor([1]),
            2.0,
            0.5,
        )
        expected_fruit = torch.tensor(math.log(NUM_PRODUCE))
        expected_freshness = torch.tensor(math.log(2))
        self.assertTrue(torch.isclose(fruit_loss, expected_fruit, atol=1e-5))
        self.assertTrue(torch.isclose(freshness_loss, expected_freshness, atol=1e-5))
        self.assertTrue(torch.isclose(total, 2 * expected_fruit + 0.5 * expected_freshness, atol=1e-5))

    def test_each_backbone_has_two_heads_and_trainable_weights(self) -> None:
        images = torch.rand(2, 3, 224, 224)
        fruit_targets = torch.tensor([0, 20])
        freshness_targets = torch.tensor([0, 1])
        for name in MODEL_NAMES:
            with self.subTest(model=name):
                model = build_model(name, pretrained=False)
                total, trainable = count_parameters(model)
                self.assertGreater(total, 0)
                self.assertEqual(total, trainable)
                outputs = model(images)
                self.assertEqual(tuple(outputs["produce_logits"].shape), (2, NUM_PRODUCE))
                self.assertEqual(tuple(outputs["freshness_logits"].shape), (2, NUM_FRESHNESS))
                self.assertEqual(tuple(outputs["fruit"].shape), (2, NUM_PRODUCE))
                loss, _, _ = multitask_loss(outputs, fruit_targets, freshness_targets, 1.0, 1.0)
                loss.backward()
                self.assertTrue(
                    any(
                        parameter.grad is not None and torch.any(parameter.grad != 0)
                        for parameter in model.parameters()
                        if parameter.requires_grad
                    )
                )


if __name__ == "__main__":
    unittest.main()
