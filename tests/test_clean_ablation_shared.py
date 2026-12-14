"""CPU regression tests for the shared frozen-backbone implementation."""
import unittest

import numpy as np

from scripts.hanguard import clean_ablation_backbone as backbone
from scripts.hanguard import clean_ablation_metrics as metrics
from scripts.hanguard import clean_ablation_queue as queue
from scripts.hanguard import clean_ablation_study as study


class SharedImplementationTests(unittest.TestCase):
    def test_registration_covers_the_complete_frozen_implementation(self):
        paths = {path.relative_to(study.ROOT).as_posix() for path in study.source_closure()}
        for module in (backbone, metrics, queue):
            self.assertIn("scripts/hanguard/" + module.__name__.split(".")[-1] + ".py", paths)
        self.assertIn("scripts/hanguard/remediated_dataset_contract.py", paths)
        self.assertIn("tests/test_clean_ablation_shared.py", paths)
        self.assertTrue(all(path.startswith(("scripts/hanguard/", "tests/")) for path in paths))

    def test_microbatches_obey_padding_and_keep_singleton_overflow(self):
        groups = backbone.microbatches(
            [4, 2, 3, 0, 1], [7, 25, 1, 6, 1], token_budget=24, max_micro=4, pad_multiple=4)
        self.assertEqual([group.tolist() for group in groups], [[4, 2], [3, 0], [1]])

    def test_threshold_keeps_tied_scores_together_and_uses_nearest_half(self):
        threshold = metrics.accuracy_threshold([1, 0, 1, 0], [.25, .25, .6, .6])
        self.assertEqual(threshold, .6)
        result = metrics.binary_metrics([1, 0, 1, 0], [.25, .25, .6, .6], threshold)
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 1, 1, 1))
        self.assertEqual(result["accuracy"], .5)
        self.assertEqual(result["f1"], .5)

    def test_bootstrap_pairs_predictions_by_group(self):
        labels = np.array([1, 0, 0, 1, 1])
        result = metrics.group_cluster_bootstrap(
            labels, labels, 1 - labels, ["a", "a", "b", "b", "b"], n_resamples=17)
        self.assertEqual(result["groups"], 2)
        for field in ("accuracy", "f1"):
            self.assertEqual(result[field]["delta"], 1.0)
            self.assertEqual(result[field]["ci95"], [1.0, 1.0])

    def test_only_allowed_empty_cards_with_enough_memory_can_start(self):
        cards = [
            dict(index=0, free_gib=20., pids=[]),
            dict(index=1, free_gib=19., pids=[]),
            dict(index=2, free_gib=48., pids=[1234]),
            dict(index=3, free_gib=48., pids=[]),
        ]
        self.assertEqual(queue.empty_cards(cards, [0, 1, 2], 20.), [0])


if __name__ == "__main__":
    unittest.main()
