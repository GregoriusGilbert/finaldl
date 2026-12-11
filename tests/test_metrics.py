"""Metric aggregation used for model selection.

Synthetic integer predictions only. These tests do not read the dataset and
their scores are not model performance.
"""

import unittest

from torch import nn

from foodguard.metrics import (
    aggregate_latency_ms,
    classification_scores,
    confusion_counts,
    mean_f1,
    sum_epoch_seconds,
)
from foodguard.models import count_parameters


class MetricTests(unittest.TestCase):
    def test_perfect_predictions_score_one(self) -> None:
        labels = [0, 1, 0, 1]
        scores = classification_scores(labels, labels, ["fresh", "rotten"])
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["f1_macro"], 1.0)

    def test_mean_f1_averages_the_two_tasks(self) -> None:
        fruit = classification_scores([0, 1, 2, 0], [0, 1, 2, 0], ["a", "b", "c"])
        freshness = classification_scores([0, 0, 1, 1], [0, 1, 1, 1], ["fresh", "rotten"])
        self.assertEqual(freshness["accuracy"], 0.75)
        self.assertAlmostEqual(mean_f1(fruit, freshness), (1.0 + float(freshness["f1_macro"])) / 2)

    def test_binary_scores_include_support_weighted_metrics_and_confusion(self) -> None:
        # Hand count: two true fresh predicted fresh, one fresh predicted rotten, one rotten correct.
        scores = classification_scores([0, 0, 0, 1], [0, 0, 1, 1], ["fresh", "rotten"])
        self.assertEqual(scores["accuracy"], 0.75)
        self.assertAlmostEqual(float(scores["precision_macro"]), 0.75)
        self.assertAlmostEqual(float(scores["recall_macro"]), 5 / 6)
        self.assertAlmostEqual(float(scores["f1_macro"]), (0.8 + (2 / 3)) / 2)
        self.assertAlmostEqual(float(scores["precision_weighted"]), 0.875)
        self.assertAlmostEqual(float(scores["recall_weighted"]), 0.75)
        self.assertAlmostEqual(float(scores["f1_weighted"]), (3 * 0.8 + (2 / 3)) / 4)
        per_class = scores["per_class"]
        self.assertIsInstance(per_class, dict)
        self.assertEqual(per_class["fresh"]["support"], 3)
        self.assertEqual(per_class["rotten"]["support"], 1)
        self.assertAlmostEqual(float(per_class["fresh"]["precision"]), 1.0)
        self.assertAlmostEqual(float(per_class["fresh"]["recall"]), 2 / 3)
        self.assertAlmostEqual(float(per_class["fresh"]["f1"]), 0.8)
        self.assertAlmostEqual(float(per_class["rotten"]["precision"]), 0.5)
        self.assertAlmostEqual(float(per_class["rotten"]["recall"]), 1.0)
        self.assertAlmostEqual(float(per_class["rotten"]["f1"]), 2 / 3)
        self.assertEqual(scores["confusion_matrix"], [[2, 1], [0, 1]])
        self.assertEqual(confusion_counts([0, 0, 0, 1], [0, 0, 1, 1], ["fresh", "rotten"]), [[2, 1], [0, 1]])

    def test_multiclass_confusion_counts_each_true_predicted_pair(self) -> None:
        scores = classification_scores([0, 1, 2, 1], [0, 2, 2, 1], ["apple", "banana", "orange"])
        self.assertEqual(scores["confusion_matrix"], [[1, 0, 0], [0, 1, 1], [0, 0, 1]])
        per_class = scores["per_class"]
        self.assertIsInstance(per_class, dict)
        self.assertEqual(per_class["apple"]["support"], 1)
        self.assertEqual(per_class["banana"]["support"], 2)
        self.assertEqual(per_class["orange"]["support"], 1)
        self.assertEqual(scores["accuracy"], 0.75)

    def test_label_pairs_must_be_complete_and_inside_the_class_list(self) -> None:
        with self.assertRaises(ValueError):
            classification_scores([], [], ["fresh", "rotten"])
        with self.assertRaises(ValueError):
            classification_scores([0, 1], [0], ["fresh", "rotten"])
        with self.assertRaises(ValueError):
            classification_scores([0, 2], [0, 1], ["fresh", "rotten"])

    def test_latency_summary_uses_only_the_supplied_samples(self) -> None:
        summary = aggregate_latency_ms([10.0, 30.0, 20.0, 40.0])
        self.assertEqual(summary["count"], 4)
        self.assertEqual(summary["mean_ms"], 25.0)
        self.assertEqual(summary["median_ms"], 25.0)
        self.assertEqual(summary["min_ms"], 10.0)
        self.assertEqual(summary["max_ms"], 40.0)
        single = aggregate_latency_ms([12.5])
        self.assertEqual(single["mean_ms"], 12.5)
        self.assertEqual(single["median_ms"], 12.5)
        with self.assertRaises(ValueError):
            aggregate_latency_ms([])
        with self.assertRaises(ValueError):
            aggregate_latency_ms([1.0, -0.1])

    def test_training_duration_is_the_sum_of_recorded_epoch_seconds(self) -> None:
        self.assertEqual(sum_epoch_seconds([1.5, 2.5, 0.0]), 4.0)
        self.assertEqual(sum_epoch_seconds([]), 0.0)
        with self.assertRaises(ValueError):
            sum_epoch_seconds([1.0, -2.0])

    def test_parameter_count_separates_frozen_weights(self) -> None:
        layer = nn.Linear(3, 2)
        total, trainable = count_parameters(layer)
        self.assertEqual(total, 8)
        self.assertEqual(trainable, 8)
        layer.weight.requires_grad_(False)
        total, trainable = count_parameters(layer)
        self.assertEqual(total, 8)
        self.assertEqual(trainable, 2)


if __name__ == "__main__":
    unittest.main()
