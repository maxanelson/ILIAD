import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse

from iliad.reference_io import load_reference


class ReferenceIOTest(unittest.TestCase):
    def test_selected_rds_matrix_is_read_from_zip(self):
        import pyreadr

        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = pd.DataFrame({"B": [1.0, 2.0], "T": [3.0, 4.0]}, index=["A", "B"])
            rds = root / "selected.rds"
            pyreadr.write_rds(str(rds), reference)
            with zipfile.ZipFile(root / "ref.zip", "w") as archive:
                archive.write(rds, "selected.rds")
            result = load_reference(root, {
                "path": "ref.zip", "format": "rds", "rds_member": "selected.rds"
            })
            pd.testing.assert_frame_equal(result, reference, check_names=False)

    def test_h5ad_single_cells_are_averaged_after_library_normalization(self):
        adata = SimpleNamespace(
            X=sparse.csr_matrix([[2, 0], [1, 1], [0, 4]]),
            layers={},
            var_names=pd.Index(["gene_a", "gene_b"]),
            var=pd.DataFrame(index=["gene_a", "gene_b"]),
            obs=pd.DataFrame({"type": ["B", "B", "T"]}),
            obs_names=pd.Index(["cell1", "cell2", "cell3"]),
        )
        fake = SimpleNamespace(read_h5ad=lambda _: adata)
        config = {
            "path": "reference.h5ad", "format": "h5ad",
            "h5ad": {"representation": "single_cell", "cell_type_column": "type",
                     "gene_symbol_column": None, "counts_layer": None},
        }
        with patch.dict(sys.modules, {"anndata": fake}):
            result = load_reference(Path("/tmp"), config)
        expected = pd.DataFrame({"B": [0.75, 0.25], "T": [0.0, 1.0]},
                                index=["gene_a", "gene_b"])
        pd.testing.assert_frame_equal(result, expected)

    def test_h5ad_profiles_preserve_gene_and_cell_type_axes(self):
        adata = SimpleNamespace(
            X=np.array([[1., 2.], [3., 4.]]),
            layers={},
            var_names=pd.Index(["g1", "g2"]),
            var=pd.DataFrame(index=["g1", "g2"]),
            obs_names=pd.Index(["B", "T"]),
        )
        config = {"path": "ref.h5ad", "format": "h5ad",
                  "h5ad": {"representation": "profiles", "counts_layer": None,
                           "gene_symbol_column": None}}
        with patch.dict(sys.modules, {"anndata": SimpleNamespace(read_h5ad=lambda _: adata)}):
            result = load_reference(Path("/tmp"), config)
        self.assertEqual(result.index.tolist(), ["g1", "g2"])
        self.assertEqual(result.columns.tolist(), ["B", "T"])
        np.testing.assert_array_equal(result.values, [[1, 3], [2, 4]])

    def test_h5ad_categorical_gene_symbol_column_and_nan_rejection(self):
        adata = SimpleNamespace(
            X=np.array([[1., 2.], [3., 4.]]),
            layers={},
            var_names=pd.Index(["ENSG1", "ENSG2"]),
            var=pd.DataFrame({"symbol": pd.Categorical(["GENE1", "GENE2"])}, index=["ENSG1", "ENSG2"]),
            obs_names=pd.Index(["B", "T"]),
        )
        config = {
            "path": "ref.h5ad",
            "format": "h5ad",
            "h5ad": {"representation": "profiles", "counts_layer": None, "gene_symbol_column": "symbol"},
        }
        with patch.dict(sys.modules, {"anndata": SimpleNamespace(read_h5ad=lambda _: adata)}):
            result = load_reference(Path("/tmp"), config)
        self.assertEqual(result.index.tolist(), ["GENE1", "GENE2"])
        self.assertNotIsInstance(result.index, pd.CategoricalIndex)

        adata_bad = SimpleNamespace(
            X=np.array([[1., 2.], [3., 4.]]),
            layers={},
            var_names=pd.Index(["ENSG1", "ENSG2"]),
            var=pd.DataFrame({"symbol": pd.Categorical(["GENE1", None])}, index=["ENSG1", "ENSG2"]),
            obs_names=pd.Index(["B", "T"]),
        )
        with patch.dict(sys.modules, {"anndata": SimpleNamespace(read_h5ad=lambda _: adata_bad)}):
            with self.assertRaisesRegex(ValueError, "missing values"):
                load_reference(Path("/tmp"), config)


if __name__ == "__main__":
    unittest.main()
