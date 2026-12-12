import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


def add_gz(archive: tarfile.TarFile, name: str, contents: str) -> None:
    payload = gzip.compress(contents.encode("utf-8"))
    member = tarfile.TarInfo(name)
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


class InspectionTest(unittest.TestCase):
    def test_liu_barcode_labels_are_matched_without_prefix_collisions(self):
        from iliad.qc import match_candidates

        candidates = {
            "CD23": {"aliases": ["CD23", "FCER2"]},
            "PD-L2": {"aliases": ["CD273", "PD-L2"]},
        }
        panel = [
            "CD23.TCTGTATAACCGTCT",
            "CD235a..Glycophorin.A..AGAGTATGTATGGGA",
            "CD273...B7.DC_.PD.L2..TCAACGCTTGGCTAG",
        ]
        matches = match_candidates(panel, candidates)
        self.assertEqual(matches["CD23"], ["CD23.TCTGTATAACCGTCT"])
        self.assertEqual(matches["PD-L2"], [panel[2]])

    def test_reports_paired_spots_pla_corrections_and_candidate_labels(self):
        with TemporaryDirectory() as directory:
            data_dir = Path(directory)
            with tarfile.open(data_dir / "GSE213264_RAW.tar", "w") as archive:
                add_gz(
                    archive, "GSM6578062_humantonsil_RNA.tsv.gz",
                    '"CD86"\t"FCER2"\n"1x1"\t3\t0\n"1x2"\t0\t2\n',
                )
                add_gz(
                    archive, "folder/GSM6578071_protein.tsv.gz",
                    "\t1x1\t2x2\nCD273\t3\t0\nCD86\t2\t0\nCD106\t1\t0\n"
                    "CD54\t2\t0\nCD23\t3\t0\n",
                )

            sections = [
                ("A1", "GSM9156293", "GSM9156300"),
                ("B1", "GSM9156294", "GSM9156303"),
                ("D1", "GSM9156297", "GSM9156305"),
            ]
            with tarfile.open(data_dir / "GSE304749_RAW.tar", "w") as archive:
                for section, rna, pla in sections:
                    prefix = f"{rna}_{section}"
                    add_gz(archive, f"{prefix}_barcodes.tsv.gz", "AAAA-1\nCCCC-1\n")
                    add_gz(
                        archive, f"{prefix}_features.tsv.gz",
                        "id1\tCD86\tGene Expression\nid2\tMKI67\tGene Expression\n"
                        "id3\tFCER2\tAntibody Capture\n",
                    )
                    add_gz(
                        archive, f"{prefix}_matrix.mtx.gz",
                        "%%MatrixMarket matrix coordinate integer general\n%\n3 2 1\n1 1 3\n",
                    )
                    add_gz(
                        archive, f"{prefix}_tissue_positions.csv.gz",
                        "barcode,in_tissue,array_row,array_col\nAAAA-1,1,1,1\nCCCC-1,0,1,2\n",
                    )
                    add_gz(
                        archive, f"{pla}_{section}-PLA_count_matrix.txt.gz",
                        "\tAAAA\tCCCC\nPDL2_A:CD86_B\t5\t2\nVCAM1_B:CD23_B\t1\t0\n"
                        "ICAM1_A:VCAM1_B\t1\t0\nCD23_A:CD86_A\t1\t1\n"
                        "HLADPRQ_A:CD999_B\t1\t0\n",
                    )

            report_path = data_dir / "phase1_qc.json"
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/01_fetch_and_inspect.py"),
                 "--data-dir", directory, "--report", str(report_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(report_path.read_text())
            self.assertEqual(json.loads(result.stdout), report)
            self.assertEqual(report["spatial_cite"]["paired_spots"], 1)
            self.assertEqual(report["spatial_cite"]["rna_only_spots"], 1)
            self.assertEqual(report["spatial_cite"]["candidate_labels"]["PD-L2"], ["CD273"])
            self.assertEqual(report["shared_gene_symbols_across_all_sections"], 1)
            self.assertEqual(
                report["transfer_candidates_present_in_all_sections"],
                ["PD-L2", "CD86", "VCAM1", "ICAM1", "CD23"],
            )
            self.assertEqual(report["transfer_candidates_needing_review"], [])
            a1 = report["sprox_sections"]["A1"]
            self.assertEqual(a1["paired_spots"], 2)
            self.assertEqual(a1["in_tissue_paired_spots"], 1)
            self.assertEqual(a1["unique_filtered_pla_pairs"], 3)
            self.assertIn("CD40", a1["protein_panel"])
            self.assertNotIn("CD999", a1["protein_panel"])
            self.assertEqual(report["sprox_sections"]["B1"]["donor_group"], a1["donor_group"])

    def test_missing_inputs_list_both_archives(self):
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/01_fetch_and_inspect.py"),
                 "--data-dir", directory],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            for archive in ("GSE213264_RAW.tar", "GSE304749_RAW.tar"):
                self.assertIn(str(Path(directory) / archive), result.stderr)
