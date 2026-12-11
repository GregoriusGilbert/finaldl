"""Class-weighted multi-task loss tests."""

import unittest
from collections import Counter

import torch

from foodguard.losses import inverse_frequency_weights, multitask_loss


class LossTests(unittest.TestCase):
    def test_inverse_frequency_mean_is_one(self) -> None:
        weights = inverse_frequency_weights(Counter({0: 10, 1: 20}), num_classes=2)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=5)

    def test_multitask_finite_backward(self) -> None:
        outputs = {
            "produce_logits": torch.randn(4, 21, requires_grad=True),
            "freshness_logits": torch.randn(4, 2, requires_grad=True),
        }
        produce = torch.tensor([0, 1, 2, 3])
        freshness = torch.tensor([0, 1, 0, 1])
        weights = inverse_frequency_weights(Counter({i: 5 for i in range(21)}), 21)
        total, _, _ = multitask_loss(
            outputs,
            produce,
            freshness,
            produce_class_weights=weights,
            freshness_class_weights=inverse_frequency_weights(Counter({0: 3, 1: 3}), 2),
        )
        self.assertTrue(torch.isfinite(total))
        total.backward()


if __name__ == "__main__":
    unittest.main()