import unittest

import numpy as np

from iliad.eval import block_bootstrap_ci, evaluate_baseline_cv
from iliad.splits import create_spatial_folds


class BaselineEvaluationTest(unittest.TestCase):
    def test_block_bootstrap_ci_detects_clear_improvement_over_baseline(self):
        rng = np.random.default_rng(7)
        blocks = np.repeat(np.arange(16), 10)
        y = rng.normal(size=len(blocks))
        pred_base = 0.2 * y + rng.normal(0, 0.9, size=len(blocks))
        pred_good = 0.8 * y + rng.normal(0, 0.4, size=len(blocks))
        res = block_bootstrap_ci(
            y, pred_good, blocks, baseline_predicted=pred_base, n_bootstrap=300, random_seed=42
        )
        self.assertGreater(res["delta_r2_ci_low"], 0.0)
        self.assertGreater(res["delta_pearson_ci_low"], 0.0)
        self.assertLess(res["delta_r2_p_gt0"], 0.05)

    def test_validation_labels_do_not_change_that_folds_predictions(self):
        ids = [f"{x}x{y}" for x in range(10) for y in range(4)]
        coords = np.array([(x * 25, y * 25) for x in range(10) for y in range(4)])
        folds = create_spatial_folds(ids, coords, block_size_um=50, buffer_um=25)
        x = np.column_stack((np.linspace(0.01, 0.99, len(ids)), np.linspace(.99, .01, len(ids))))
        y = np.column_stack((3 + x[:, 0], x[:, 0] ** 2))
        args = (ids, x, ["B", "T"], y, ["a", "b"], folds)
        rows, predicted, fold_by_spot = evaluate_baseline_cv(*args)
        changed = y.copy()
        validation = np.array([ids.index(spot) for spot in folds[0]["validation"]])
        changed[validation] += 100
        _, predicted_changed, _ = evaluate_baseline_cv(
            ids, x, ["B", "T"], changed, ["a", "b"], folds
        )
        np.testing.assert_allclose(predicted[validation], predicted_changed[validation])
        self.assertEqual(len([r for r in rows if r["scope"] == "pooled_oof"]), 2)
        self.assertEqual(len([r for r in rows if r["scope"] == "fold_mean"]), 2)
        self.assertEqual(len([r for r in rows if r["scope"] == "fold_sd"]), 2)
        self.assertTrue(np.isfinite(predicted).all())
        self.assertEqual(len(fold_by_spot), len(ids))


if __name__ == "__main__":
    unittest.main()
