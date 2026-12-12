import gzip
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from iliad.transfer import align_unsupervised_rna, load_sprox_pla, make_visium_spatial_blocks, parse_pla_pair


class TransferTest(unittest.TestCase):
    def test_parse_pla_pair_applies_corrections_and_filters(self):
        cfg = {
            "left_probe_corrections": {"VCAM1_B": "CD40_A"},
            "excluded_probes": ["HLADPRQ"],
        }
        self.assertEqual(parse_pla_pair("VCAM1_B:ITGA4_B", cfg), ("CD40", "ITGA4"))
        self.assertEqual(parse_pla_pair("VCAM1_A:ITGA4_B", cfg), ("VCAM1", "ITGA4"))
        self.assertIsNone(parse_pla_pair("CD86_B:CD28_B", cfg))
        self.assertIsNone(parse_pla_pair("VCAM1_A:CD28_A", cfg))
        self.assertIsNone(parse_pla_pair("HLADPRQ_A:CD28_B", cfg))

    def test_load_sprox_pla_aggregates_single_protein_and_proximity_pairs(self):
        with TemporaryDirectory() as tmp:
            arc_path = Path(tmp) / "sprox.tar"
            pos_csv = (
                "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n"
                "AAAC-1,1,0,0,10,10\n"
                "AAAG-1,1,1,2,20,30\n"
            )
            pla_txt = (
                "PLA_pair\tAAAC-1\tAAAG-1\n"
                "VCAM1_A:ITGA4_B\t10\t2\n"
                "VCAM1_B:CD29_B\t5\t5\n"
                "CD23_A:CD21_B\t1\t8\n"
                "CD86_B:CD28_B\t99\t99\n"
            )
            with tarfile.open(arc_path, "w") as tar:
                for name, text in [
                    ("GSM1_A1_tissue_positions.csv.gz", pos_csv),
                    ("GSM2_A1-PLA_count_matrix.txt.gz", pla_txt),
                ]:
                    buf = io.BytesIO()
                    with gzip.GzipFile(fileobj=buf, mode="wb") as gz:
                        gz.write(text.encode("utf-8"))
                    data = buf.getvalue()
                    info = tarfile.TarInfo(name=name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))

            res = load_sprox_pla(
                arc_path,
                "A1",
                {"donor_group": "d1", "rna_sample": "GSM1", "pla_sample": "GSM2"},
                {"left_probe_corrections": {"VCAM1_B": "CD40_A"}, "excluded_probes": ["HLADPRQ"]},
                ["AAAC-1", "AAAG-1"],
            )
            # VCAM1_B was remapped to CD40_A, so VCAM1 raw count is 10 and 2 (not 15 and 7)!
            np.testing.assert_allclose(res["protein_raw"]["VCAM1"].to_numpy(), [10.0, 2.0])
            np.testing.assert_allclose(res["protein_raw"]["CD40"].to_numpy(), [5.0, 5.0])
            np.testing.assert_allclose(res["proximity_raw"]["VCAM1:ITGA4"].to_numpy(), [10.0, 2.0])
            np.testing.assert_allclose(res["proximity_raw"]["CD23:CD21"].to_numpy(), [1.0, 8.0])
            self.assertEqual(res["coords"].shape, (2, 2))

    def test_unsupervised_rna_alignment_matches_reference_moments(self):
        rng = np.random.default_rng(1)
        x_ref = rng.uniform(0.5, 2.5, size=(100, 10))
        x_tgt = rng.uniform(2.0, 8.0, size=(80, 10))
        aligned = align_unsupervised_rna(x_tgt, x_ref, nonnegative=False)
        np.testing.assert_allclose(aligned.mean(axis=0), x_ref.mean(axis=0), atol=1e-6)
        np.testing.assert_allclose(aligned.std(axis=0), x_ref.std(axis=0), atol=1e-6)
        aligned_pos = align_unsupervised_rna(x_tgt, x_ref, nonnegative=True)
        self.assertTrue((aligned_pos >= 0).all())
        blocks = make_visium_spatial_blocks(rng.uniform(0, 50, size=(80, 2)), n_grid=4)
        self.assertEqual(len(blocks), 80)


if __name__ == "__main__":
    unittest.main()
