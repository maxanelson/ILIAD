import unittest

import numpy as np

from iliad.eval import evaluate_multimodal_cv
from iliad.models.elastic_net import CellTypeElasticNet, KernelElasticNet
from iliad.models.inmf import CellTypeINMFModel
from iliad.preprocessing import FoldRNAPreprocessor, normalize_rna_log1p_cp10k
from iliad.splits import create_spatial_folds


class Phase3ModelsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(123)
        self.ids = [f"{x}x{y}" for x in range(10) for y in range(6)]
        self.coords = np.array([(x * 50, y * 50) for x in range(10) for y in range(6)], dtype=float)
        n = len(self.ids)
        self.folds = create_spatial_folds(
            self.ids, self.coords, block_size_um=100, buffer_um=50, n_folds=3,
            strategy="buffered_2d_spatial_blocks", random_seed=42,
        )
        self.ct_names = ["B", "T", "FDC"]
        raw_ct = rng.dirichlet([1.0, 1.0, 1.0], size=n)
        self.ct = raw_ct

        # Construct nonnegative synthetic RNA with two shared latent programs + target gene
        self.gene_names = ["VCAM1", "FCER2"] + [f"G{i}" for i in range(28)]
        z1 = rng.gamma(2.0, 1.0, size=n)
        z2 = rng.gamma(2.0, 1.0, size=n)
        W_syn = rng.uniform(0.0, 1.0, size=(2, len(self.gene_names)))
        W_syn[0, 2:10] += 3.0
        W_syn[1, 10:18] += 3.0
        counts = rng.poisson(np.maximum(np.outer(z1, W_syn[0]) + np.outer(z2, W_syn[1]) + 1.0, 0.1) * 10)
        self.rna = normalize_rna_log1p_cp10k(counts)
        # Targets depend on both cell types and latent RNA programs
        y1 = 2.0 * self.ct[:, 0] + 1.5 * z1 + rng.normal(0, 0.2, size=n)
        y2 = 1.0 * self.ct[:, 1] + 1.2 * z2 + 0.5 * (z1 * self.ct[:, 2]) + rng.normal(0, 0.2, size=n)
        self.targets = np.column_stack([y1, y2])
        self.target_names = ["VCAM1", "CD23"]

    def test_preprocessor_excludes_target_genes_and_is_leak_free(self):
        pre = FoldRNAPreprocessor(n_hvg=15, min_spots_expressed=2, exclude_genes=["VCAM1", "FCER2"])
        x_tr = pre.fit_transform(self.rna[:40], self.gene_names)
        self.assertEqual(x_tr.shape, (40, 15))
        self.assertNotIn("VCAM1", pre.selected_genes_)
        self.assertNotIn("FCER2", pre.selected_genes_)
        # Reordered columns at transform time must match identically
        perm = np.arange(len(self.gene_names))[::-1]
        x_val_a = pre.transform(self.rna[40:], self.gene_names)
        x_val_b = pre.transform(self.rna[40:, perm], [self.gene_names[i] for i in perm])
        np.testing.assert_allclose(x_val_a, x_val_b)

    def test_all_three_models_are_leak_free_and_return_finite_predictions(self):
        factories = {
            "en": lambda: CellTypeElasticNet(
                n_hvg=20, min_spots_expressed=2, exclude_genes=["VCAM1"],
                l1_ratios=(0.2, 0.8), n_alphas=10, inner_cv_folds=3, max_iter=1000, random_state=7,
            ),
            "kernel_en": lambda: KernelElasticNet(
                n_hvg=20, min_spots_expressed=2, n_pca=8, n_components=20,
                gamma_multipliers=(0.5, 2.0), l1_ratios=(0.2, 0.7), n_alphas=8,
                inner_cv_folds=3, max_iter=1000, random_state=7,
            ),
            "inmf": lambda: CellTypeINMFModel(
                n_factors=5, n_niches=3, lam=2.0, n_hvg=20, min_spots_expressed=2,
                inmf_max_iter=25, l1_ratios=(0.2, 0.8), n_alphas=10, inner_cv_folds=3,
                en_max_iter=1000, random_state=7,
            ),
        }
        val_idx = np.array([self.ids.index(s) for s in self.folds[0]["validation"]])
        changed_targets = self.targets.copy()
        changed_targets[val_idx] += 500.0

        for name, factory in factories.items():
            metrics, pred_a, _, models = evaluate_multimodal_cv(
                factory, self.ids, self.ct, self.ct_names, self.rna, self.gene_names,
                self.targets, self.target_names, self.folds, coordinates_um=self.coords,
            )
            _, pred_b, _, _ = evaluate_multimodal_cv(
                factory, self.ids, self.ct, self.ct_names, self.rna, self.gene_names,
                changed_targets, self.target_names, self.folds, coordinates_um=self.coords,
            )
            self.assertTrue(np.isfinite(pred_a).all(), msg=name)
            # Validation labels must not affect that fold's predictions
            np.testing.assert_allclose(pred_a[val_idx], pred_b[val_idx], atol=1e-7, err_msg=name)
            pooled = {r["target"]: r["r2"] for r in metrics if r["scope"] == "pooled_oof"}
            self.assertGreater(pooled["VCAM1"], 0.3, msg=f"{name} failed to recover signal")
            self.assertIsInstance(models[0].feature_importance(), dict)
            if name == "inmf":
                top_genes = models[0].top_factor_genes(top_n=3)
                self.assertEqual(len(top_genes), 5)


if __name__ == "__main__":
    unittest.main()
