import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from iliad.models.baseline import CellTypeBaseline


class CellTypeBaselineTest(unittest.TestCase):
    def setUp(self):
        self.features = np.array([[0, 1], [1, 0], [2, 1], [1, 2]], dtype=float)
        self.target = 3 + 2 * self.features[:, 0] - self.features[:, 1]
        self.names = ["B_cells", "T_cells"]

    def test_single_and_multiple_protein_predictions(self):
        model = CellTypeBaseline().fit(
            self.features,
            self.target,
            feature_names=self.names,
            target_names=["CD23"],
        )
        predictions = model.predict(self.features, feature_names=self.names)
        self.assertEqual(predictions.shape, (4,))
        np.testing.assert_allclose(predictions, self.target)
        self.assertAlmostEqual(model.feature_importance()["CD23"]["B_cells"], 2)
        self.assertAlmostEqual(model.feature_importance()["CD23"]["T_cells"], -1)

        targets = np.column_stack((self.target, self.target * 2))
        model.fit(self.features, targets, feature_names=self.names, target_names=["a", "b"])
        predictions = model.predict(self.features, feature_names=self.names)
        self.assertEqual(predictions.shape, (4, 2))
        np.testing.assert_allclose(predictions, targets)
        self.assertAlmostEqual(model.feature_importance()["b"]["B_cells"], 4)

    def test_rejects_reordered_features_and_invalid_fits(self):
        model = CellTypeBaseline()
        with self.assertRaises(NotFittedError):
            model.predict(self.features, feature_names=self.names)
        model.fit(self.features, self.target, feature_names=self.names)
        with self.assertRaisesRegex(ValueError, "names and order"):
            model.predict(self.features[:, ::-1], feature_names=self.names[::-1])
        with self.assertRaisesRegex(ValueError, "unique"):
            model.fit(self.features, self.target, feature_names=["B", "B"])
        with self.assertRaisesRegex(ValueError, "finite"):
            model.fit(self.features, [0, 1, np.nan, 3], feature_names=self.names)
        np.testing.assert_allclose(
            model.predict(self.features, feature_names=self.names), self.target
        )


if __name__ == "__main__":
    unittest.main()
