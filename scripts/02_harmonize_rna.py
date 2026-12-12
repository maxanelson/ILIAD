#!/usr/bin/env python3
"""Retain all unambiguous RNA genes shared across the four spatial sections."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile
from tempfile import NamedTemporaryFile

from scipy import sparse
import yaml

from iliad.harmonize import read_cite_subset, read_sprox_subset, shared_gene_table
from iliad.io import spatial_cite_axes, visium_rna


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/rna"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_npz(path, matrix):
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
    try:
        sparse.save_npz(temporary, matrix)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    config = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    cite, sprox = config["spatial_cite"], config["sprox"]
    cite_path, sprox_path = RAW / cite["archive"], RAW / sprox["archive"]
    try:
        with tarfile.open(cite_path, "r:*") as archive:
            _, cite_genes = spatial_cite_axes(archive, cite["rna_sample"])
        gene_sets = {"spatial_cite": cite_genes}
        with tarfile.open(sprox_path, "r:*") as archive:
            for section, sample in sprox["sections"].items():
                _, genes, _ = visium_rna(archive, f"{sample['rna_sample']}_{section}")
                gene_sets[section] = genes
        mapping, report = shared_gene_table(gene_sets, canonical_dataset="A1")
        OUTPUT.mkdir(parents=True, exist_ok=True)
        spot_ids, matrix = read_cite_subset(
            cite_path, cite["rna_sample"], mapping["spatial_cite"].tolist()
        )
        save_npz(OUTPUT / "spatial_cite_counts.npz", matrix)
        (OUTPUT / "spatial_cite_spots.txt").write_text("\n".join(spot_ids) + "\n")
        shapes = {"spatial_cite": list(matrix.shape)}
        for section, sample in sprox["sections"].items():
            spot_ids, matrix = read_sprox_subset(
                sprox_path, f"{sample['rna_sample']}_{section}", mapping[section].tolist()
            )
            save_npz(OUTPUT / f"sprox_{section}_counts.npz", matrix)
            (OUTPUT / f"sprox_{section}_spots.txt").write_text("\n".join(spot_ids) + "\n")
            shapes[section] = list(matrix.shape)
        mapping.to_csv(OUTPUT / "gene_mapping.csv", index=False)
        report.update(
            dataset_shapes=shapes,
            archives={cite["archive"]: sha256(cite_path), sprox["archive"]: sha256(sprox_path)},
            matrix_format="CSR spots by genes; columns follow gene_mapping.csv",
            spots="Rows follow each accompanying spot ID text file",
            counts="Deposited counts; no normalization or feature selection",
        )
        (OUTPUT / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"genes": len(mapping), "shapes": shapes}, indent=2))
    except (OSError, ValueError) as error:
        sys.exit(f"RNA harmonization failed: {error}")


if __name__ == "__main__":
    main()
