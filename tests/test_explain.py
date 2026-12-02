"""Checks that permutation importance scores both parts of the final blend."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import RANDOM_STATE
from explain import blend_importance


class ColumnModel:
    def predict_proba(self, X):
        p = X["signal"].to_numpy()
        return np.column_stack([1 - p, p])


class BlendImportanceTests(unittest.TestCase):
    def setUp(self):
        self.test = pd.DataFrame({
            "y": [0, 0, 1, 1, 0, 1, 0, 1],
            "signal": [.1, .2, .9, .8, .3, .7, .4, .6],
            "unused": [1.] * 8,
        })
        self.cols = ["signal", "unused"]

    def test_text_only_blend_ignores_structured_features(self):
        text_scores = .1 + .8 * self.test.y.to_numpy()
        importance, metadata = blend_importance(ColumnModel(), text_scores, self.test,
                                                self.cols, text_weight=1.)
        importance = importance.set_index("feature")
        self.assertEqual(metadata["baseline_roc_auc"], 1.)
        self.assertTrue((importance.loc[self.cols, "importance"] == 0).all())
        self.assertGreater(importance.loc["text", "importance"], .1)

    def test_tree_only_blend_ignores_text_and_unused_feature(self):
        text_scores = 1 - self.test.signal.to_numpy()
        importance, _ = blend_importance(ColumnModel(), text_scores, self.test,
                                         self.cols, text_weight=0.)
        importance = importance.set_index("feature")
        self.assertEqual(importance.loc["text", "importance"], 0.)
        self.assertEqual(importance.loc["unused", "importance"], 0.)
        self.assertGreater(importance.loc["signal", "importance"], .1)

    def test_mixed_scores_match_full_input_permutation(self):
        text_scores = np.array([.9, .7, .0, .0, .3, .9, .1, .6])
        before = self.test.copy(deep=True)
        importance, metadata = blend_importance(ColumnModel(), text_scores, self.test,
                                                self.cols, text_weight=.5)
        importance = importance.set_index("feature")
        baseline = roc_auc_score(self.test.y, .5 * self.test.signal + .5 * text_scores)
        self.assertEqual(metadata["baseline_roc_auc"], baseline)
        self.assertNotEqual(baseline, roc_auc_score(self.test.y, self.test.signal))
        # Independently score full rows with either input shuffled and both branches active.
        rng = np.random.default_rng(RANDOM_STATE)
        signal_drops, text_drops = [], []
        for _ in range(10):
            order = rng.permutation(len(self.test))
            signal_drops.append(baseline - roc_auc_score(
                self.test.y, .5 * self.test.signal.to_numpy()[order] + .5 * text_scores))
            text_drops.append(baseline - roc_auc_score(
                self.test.y, .5 * self.test.signal + .5 * text_scores[order]))
        self.assertAlmostEqual(importance.loc["signal", "importance"], np.mean(signal_drops))
        self.assertAlmostEqual(importance.loc["text", "importance"], np.mean(text_drops))
        pd.testing.assert_frame_equal(self.test, before)


if __name__ == "__main__":
    unittest.main()
