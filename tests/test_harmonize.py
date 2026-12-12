import gzip
import io
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from iliad.harmonize import read_sprox_subset, shared_gene_table


def add_gz(archive, name, contents):
    payload = gzip.compress(contents.encode())
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


class HarmonizeTest(unittest.TestCase):
    def test_matches_hyphens_and_rejects_ambiguous_symbols(self):
        mapping, summary = shared_gene_table({
            "spatial_cite": ["A.B", "C", "D.X"],
            "A1": ["A-B", "C", "D-X", "D.X"],
            "B1": ["A-B", "C", "D-X"],
        }, "A1")
        self.assertEqual(mapping["gene"].tolist(), ["A-B", "C"])
        self.assertEqual(mapping["spatial_cite"].tolist(), ["A.B", "C"])
        self.assertEqual(summary["ambiguous_groups_by_dataset"]["A1"]["D.X"], ("D-X", "D.X"))

    def test_sprox_matrix_retains_original_barcodes_and_reorders_genes(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sprox.tar"
            prefix = "GSM_A1"
            with tarfile.open(path, "w") as archive:
                add_gz(archive, f"{prefix}_barcodes.tsv.gz", "AAAA-1\nCCCC-1\n")
                add_gz(archive, f"{prefix}_features.tsv.gz",
                       "id1\tA\tGene Expression\nid2\tB\tGene Expression\n")
                add_gz(archive, f"{prefix}_matrix.mtx.gz",
                       "%%MatrixMarket matrix coordinate integer general\n%\n"
                       "2 2 2\n1 1 7\n2 2 9\n")
                add_gz(archive, f"{prefix}_tissue_positions.csv.gz",
                       "barcode,in_tissue\nAAAA-1,1\nCCCC-1,1\n")
            spots, matrix = read_sprox_subset(path, prefix, ["B", "A"])
            self.assertEqual(spots, ["AAAA-1", "CCCC-1"])
            np.testing.assert_array_equal(matrix.toarray(), [[0, 7], [9, 0]])


if __name__ == "__main__":
    unittest.main()
