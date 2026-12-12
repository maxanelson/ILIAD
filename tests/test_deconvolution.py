import unittest

import numpy as np
import pandas as pd

from iliad.deconvolution import (
    EXCLUDED_TARGET_GENES,
    apply_reference,
    match_reference_genes,
    match_shared_genes,
    prepare_reference,
)


class ReferenceDeconvolutionTest(unittest.TestCase):
    def setUp(self):
        self.reference = pd.DataFrame(
            [[2, 0], [0, 2], [1, 1], [0, 0], [8, 9], [9, 8], [1, 2], [2, 1], [3, 3]],
            index=["GENE-A", "GENE-B", "GENE-C", "ZERO", *EXCLUDED_TARGET_GENES],
            columns=["B", "T"],
        )
        self.training_labels = [
            "GENE.A", "GENE.B", "GENE.C", "ZERO", *EXCLUDED_TARGET_GENES
        ]
        self.external_labels = [
            "GENE-A", "GENE-B", "GENE-C", "ZERO", *EXCLUDED_TARGET_GENES
        ]
        self.gene_sets = {"liu": self.training_labels, "sprox_A1": self.external_labels}

    def test_recovers_mixture_with_fixed_signature_in_different_gene_orders(self):
        signature = prepare_reference(self.reference, self.gene_sets, exclude_genes=EXCLUDED_TARGET_GENES)
        self.assertEqual(signature.excluded_reference_genes, EXCLUDED_TARGET_GENES)
        self.assertEqual(signature.excluded_dataset_genes["liu"], EXCLUDED_TARGET_GENES)
        self.assertEqual(signature.zero_reference_genes, ("ZERO",))
        self.assertEqual(signature.mappings["liu"]["match"].tolist(), ["hyphen_to_dot"] * 3)
        self.assertEqual(signature.mappings["sprox_A1"]["match"].tolist(), ["exact"] * 3)

        # The synthetic counts are a known mixture of the normalized profiles.
        weights = np.array([[0.2, 0.8], [0.7, 0.3]])
        counts = pd.DataFrame(
            weights @ signature.profiles.to_numpy().T * 100,
            columns=signature.profiles.index,
            index=["spot_1", "spot_2"],
        )
        counts["CD86"] = [5000, 1]
        expected = pd.DataFrame(weights, index=counts.index, columns=["B", "T"])

        external = counts.loc[:, ["GENE-C", "CD86", "GENE-A", "GENE-B"]]
        training = external.rename(
            columns={"GENE-A": "GENE.A", "GENE-B": "GENE.B", "GENE-C": "GENE.C"}
        )
        pd.testing.assert_frame_equal(apply_reference(signature, training), expected)
        pd.testing.assert_frame_equal(apply_reference(signature, external), expected)
        self.assertEqual(match_reference_genes(signature, external.columns)["match"].tolist(),
                         ["exact", "exact", "exact"])

        # Reference construction owns its profile data after the call.
        self.reference.loc[:, :] = 0
        pd.testing.assert_frame_equal(apply_reference(signature, external), expected)

    def test_omits_ambiguous_genes_and_uses_intersection(self):
        sets = {
            **self.gene_sets,
            "sprox_A1": [*self.external_labels, "GENE.A"],
        }
        signature = prepare_reference(self.reference, sets, exclude_genes=EXCLUDED_TARGET_GENES)
        self.assertNotIn("GENE-A", signature.profiles.index)
        self.assertEqual(
            signature.ambiguous_genes.to_dict(orient="records"),
            [{"dataset": "sprox_A1", "normalized_gene": "GENE.A",
              "labels": ("GENE-A", "GENE.A")}],
        )
        self.assertEqual(signature.profiles.index.tolist(), ["GENE-B", "GENE-C"])

        sets = {**self.gene_sets, "sprox_A1": ["GENE-B", "GENE-C", "UNUSED", "UNUSED"]}
        signature = prepare_reference(self.reference, sets, exclude_genes=EXCLUDED_TARGET_GENES)
        self.assertNotIn("GENE-A", signature.profiles.index)
        self.assertIn("GENE-A", signature.unmatched_reference_genes)
        self.assertEqual(signature.ambiguous_genes.iloc[0]["normalized_gene"], "UNUSED")

    def test_target_exclusion_is_optional_and_full_intersection_is_separate(self):
        signature = prepare_reference(self.reference, self.gene_sets)
        self.assertTrue(set(EXCLUDED_TARGET_GENES).issubset(signature.profiles.index))
        self.assertEqual(signature.excluded_reference_genes, ())
        mapping, ambiguous = match_shared_genes({
            **self.gene_sets,
            "sprox_B1": [*self.external_labels, "DUPLICATE", "DUPLICATE"],
        })
        self.assertTrue(ambiguous["normalized_gene"].eq("DUPLICATE").any())
        self.assertTrue(set(EXCLUDED_TARGET_GENES).issubset(mapping["canonical_gene"]))
        self.assertEqual(mapping.loc[0, "liu"], "GENE.A")
        self.assertEqual(mapping.loc[0, "sprox_A1"], "GENE-A")
        self.assertIn("ZERO", mapping["canonical_gene"].tolist())

    def test_rejects_missing_or_ambiguous_required_genes_and_zero_signal(self):
        signature = prepare_reference(self.reference, self.gene_sets, exclude_genes=EXCLUDED_TARGET_GENES)
        good = pd.DataFrame({"GENE.A": [1], "GENE.B": [1], "GENE.C": [1]}, index=["spot"])
        with self.assertRaisesRegex(ValueError, "missing 1 signature genes"):
            apply_reference(signature, good.drop(columns="GENE.A"))
        with self.assertRaisesRegex(ValueError, "ambiguous signature genes"):
            apply_reference(signature, good.assign(**{"GENE-A": [1]}))
        with self.assertRaisesRegex(ValueError, "positive RNA signal"):
            apply_reference(signature, good * 0)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            apply_reference(signature, good.assign(**{"GENE.A": [-1]}))

        # Duplicate features unrelated to the fixed signature do not affect it.
        extra = pd.concat(
            [good, pd.DataFrame([[1, 2]], columns=["EXTRA", "EXTRA"], index=good.index)],
            axis=1,
        )
        pd.testing.assert_frame_equal(apply_reference(signature, good), apply_reference(signature, extra))

    def test_rejects_unidentifiable_or_invalid_reference(self):
        bad = self.reference.copy()
        bad["T"] = bad["B"]
        with self.assertRaisesRegex(ValueError, "rank deficient"):
            prepare_reference(bad, self.gene_sets)
        bad = self.reference.copy()
        bad.iloc[0, 0] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            prepare_reference(bad, self.gene_sets)
        duplicate_reference = pd.concat([self.reference, self.reference.loc[["GENE-A"]]])
        with self.assertRaisesRegex(ValueError, "gene names must be unique"):
            prepare_reference(duplicate_reference, self.gene_sets)

    def test_poisson_nb_and_varw_recover_known_synthetic_mixtures(self):
        rng = np.random.default_rng(7)
        ref = pd.DataFrame(
            {
                "T": [50.0, 45.0, 1.0, 1.0, 1.0, 1.0, 500.0, 400.0],
                "B": [1.0, 1.0, 50.0, 45.0, 1.0, 1.0, 500.0, 300.0],
                "Epi": [1.0, 1.0, 1.0, 1.0, 60.0, 55.0, 500.0, 200.0],
            },
            index=["CD3D", "CD3E", "MS4A1", "CD79A", "KRT13", "SPRR3", "MALAT1", "RPLP1"],
        )
        gene_sets = {"liu": ref.index.tolist(), "sprox": ref.index.tolist()}
        sig = prepare_reference(
            ref,
            gene_sets,
            exclude_technical_genes=True,
            marker_selection={"mode": "reference_markers", "max_genes": 6, "min_expression": 1e-4, "min_fold_change_vs_median": 2.0},
            preserve_full_clean_scale=True,
        )
        self.assertEqual(set(sig.technical_genes_removed), {"MALAT1", "RPLP1"})
        self.assertNotIn("MALAT1", sig.profiles.index)
        self.assertNotIn("RPLP1", sig.profiles.index)

        true_w = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.2, 0.6]])
        # Exact noiseless expected counts under the fixed profile matrix
        counts = pd.DataFrame(
            true_w @ sig.profiles.to_numpy().T * 5000.0,
            index=["s1", "s2", "s3"],
            columns=sig.profiles.index,
        )
        for method in ("nnls", "varw_nnls", "poisson_mle", "nb_mle"):
            est = apply_reference(sig, counts, method=method, nb_dispersion=0.5, max_iter=300)
            np.testing.assert_allclose(est.to_numpy(), true_w, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
