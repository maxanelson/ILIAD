import unittest

import numpy as np

from iliad.splits import create_spatial_folds, spot_fingerprint, validate_spatial_folds


class SpatialSplitTest(unittest.TestCase):
    def setUp(self):
        self.ids = [f"{x}x{y}" for x in range(10) for y in range(6)]
        self.coordinates = np.array([(x * 25, y * 25) for x in range(10) for y in range(6)])

    def test_deterministic_under_reordering_and_buffered(self):
        kwargs = dict(block_size_um=50, buffer_um=25, n_folds=5, random_seed=42)
        folds = create_spatial_folds(self.ids, self.coordinates, **kwargs)
        reordered = np.random.default_rng(9).permutation(len(self.ids))
        other = create_spatial_folds(
            [self.ids[i] for i in reordered], self.coordinates[reordered], **kwargs
        )
        self.assertEqual(folds, other)
        validate_spatial_folds(folds, self.ids, self.coordinates, buffer_um=25)
        self.assertEqual(sum(len(f["validation"]) for f in folds), len(self.ids))
        self.assertTrue(all(f["buffer_excluded"] for f in folds))

    def test_detects_leakage_and_invalid_inputs(self):
        folds = create_spatial_folds(
            self.ids, self.coordinates, block_size_um=50, buffer_um=25
        )
        folded = folds[0]
        folded["train"].append(folded["buffer_excluded"].pop())
        with self.assertRaisesRegex(ValueError, "within the buffer"):
            validate_spatial_folds(folds, self.ids, self.coordinates, buffer_um=25)
        with self.assertRaisesRegex(ValueError, "unique"):
            create_spatial_folds(
                self.ids[:-1] + [self.ids[0]], self.coordinates,
                block_size_um=50, buffer_um=25,
            )
        with self.assertRaisesRegex(ValueError, "block column"):
            create_spatial_folds(self.ids, self.coordinates, block_size_um=500, buffer_um=25)

    def test_fingerprint_includes_coordinates_and_ignores_order(self):
        rows = [{"spot_id": "a", "x_um": 0, "y_um": 0},
                {"spot_id": "b", "x_um": 25, "y_um": 0}]
        self.assertEqual(spot_fingerprint(rows), spot_fingerprint(rows[::-1]))
        changed = [rows[0], {**rows[1], "x_um": 50}]
        self.assertNotEqual(spot_fingerprint(rows), spot_fingerprint(changed))

    def test_2d_spatial_blocks_are_deterministic_balanced_and_buffered(self):
        ids = [f"{x}x{y}" for x in range(15) for y in range(15)]
        coords = np.array([(x * 50, y * 50) for x in range(15) for y in range(15)])
        kwargs = dict(
            block_size_um=150,
            buffer_um=75,
            n_folds=5,
            random_seed=42,
            strategy="buffered_2d_spatial_blocks",
        )
        folds = create_spatial_folds(ids, coords, **kwargs)
        reordered = np.random.default_rng(11).permutation(len(ids))
        other = create_spatial_folds([ids[i] for i in reordered], coords[reordered], **kwargs)
        self.assertEqual(folds, other)
        validate_spatial_folds(folds, ids, coords, buffer_um=75)
        self.assertEqual(sum(len(f["validation"]) for f in folds), len(ids))
        self.assertTrue(all(len(f["validation_blocks"]) >= 4 for f in folds))


if __name__ == "__main__":
    unittest.main()
