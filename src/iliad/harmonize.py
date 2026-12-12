"""Match spatial RNA genes while retaining all unambiguous shared features."""

from collections import defaultdict
import csv
import gzip
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd
from scipy import io as scipy_io, sparse

from iliad.deconvolution import match_shared_genes
from iliad.io import member_text, spatial_cite_axes, visium_barcode, visium_rna


def shared_gene_table(gene_sets: dict[str, list[str]], canonical_dataset: str) -> tuple[pd.DataFrame, dict]:
    """Match exact names or hyphen-to-dot names after removing all collisions."""
    ordered = {canonical_dataset: gene_sets[canonical_dataset]}
    ordered.update({name: genes for name, genes in gene_sets.items() if name != canonical_dataset})
    mapping, ambiguity = match_shared_genes(ordered)
    if mapping.empty:
        raise ValueError("No unambiguous shared genes across the spatial datasets")
    mapping.insert(0, "gene", mapping[canonical_dataset])
    mapping = mapping.drop(columns="canonical_gene")
    report = {
        "matched_genes": len(mapping),
        "matching_rule": "exact or hyphen-to-dot; exclude any normalized collision",
        "ambiguous_groups_by_dataset": {
            name: {
                row["normalized_gene"]: row["labels"]
                for row in ambiguity.to_dict(orient="records") if row["dataset"] == name
            }
            for name in gene_sets
        },
    }
    return mapping, report


def read_cite_subset(archive_path: Path, sample: str, wanted: list[str]):
    """Load selected original RNA columns, returning a sparse spot-by-gene matrix."""
    with tarfile.open(archive_path, "r:*") as archive:
        spot_ids, features = spatial_cite_axes(archive, sample)
        if len(features) != len(set(features)) or len(wanted) != len(set(wanted)):
            raise ValueError("CITE genes must be unique")
        positions = {gene: index for index, gene in enumerate(features)}
        try:
            indices = np.array([positions[gene] for gene in wanted])
        except KeyError as error:
            raise ValueError(f"Missing CITE gene {error}") from error

        data_parts, column_parts, indptr = [], [], [0]
        with member_text(archive, f"{sample}_*.tsv*") as stream:
            header = next(stream).rstrip("\r\n").split("\t")
            if header[1:] != features:
                raise ValueError("Expected spot-by-gene CITE count matrix")
            for index, line in enumerate(stream):
                spot, text = line.rstrip("\r\n").split("\t", 1)
                spot = next(csv.reader([spot], delimiter="\t"))[0]
                if index >= len(spot_ids) or spot != spot_ids[index]:
                    raise ValueError("CITE count matrix spot order changed")
                values = np.fromstring(text, sep="\t")
                if (len(values) != len(features) or not np.isfinite(values).all()
                        or (values < 0).any() or (values != np.floor(values)).any()):
                    raise ValueError(f"Invalid RNA count row for {spot}")
                selected = values[indices]
                columns = np.flatnonzero(selected)
                data_parts.append(selected[columns].astype(np.int32))
                column_parts.append(columns.astype(np.int32))
                indptr.append(indptr[-1] + len(columns))
        if len(indptr) != len(spot_ids) + 1:
            raise ValueError("CITE matrix does not contain all indexed spots")
    matrix = sparse.csr_matrix(
        (np.concatenate(data_parts), np.concatenate(column_parts), np.array(indptr)),
        shape=(len(spot_ids), len(wanted)),
    )
    return spot_ids, matrix


def read_sprox_subset(archive_path: Path, prefix: str, wanted: list[str]):
    """Load selected original 10x RNA features in the supplied gene order."""
    with tarfile.open(archive_path, "r:*") as archive:
        barcodes, genes, _ = visium_rna(archive, prefix)
        with member_text(archive, f"{prefix}_barcodes.tsv.gz") as stream:
            original_barcodes = [line.strip() for line in stream]
        if [visium_barcode(barcode) for barcode in original_barcodes] != barcodes:
            raise ValueError(f"{prefix}: barcode normalization is inconsistent")
        # The deposited MTX rows include all feature types, so retain their row indices.
        with member_text(archive, f"{prefix}_features.tsv.gz") as stream:
            features = list(csv.reader(stream, delimiter="\t"))
        gene_rows = [(row[1], index) for index, row in enumerate(features)
                     if len(row) == 2 or (len(row) >= 3 and row[2] == "Gene Expression")]
        if [gene for gene, _ in gene_rows] != genes:
            raise ValueError(f"{prefix}: feature labels do not match the inspected RNA axes")
        locations = defaultdict(list)
        for gene, index in gene_rows:
            locations[gene].append(index)
        if any(len(locations[gene]) != 1 for gene in wanted):
            raise ValueError(f"{prefix}: wanted genes must each resolve to one MTX row")
        indices = [locations[gene][0] for gene in wanted]
        name = f"{prefix}_matrix.mtx.gz"
        member = next((member for member in archive.getmembers()
                       if Path(member.name).name == name and member.isfile()), None)
        if member is None:
            raise ValueError(f"{prefix}: missing Matrix Market member")
        with archive.extractfile(member) as raw, gzip.GzipFile(fileobj=raw) as compressed:
            matrix = scipy_io.mmread(compressed, spmatrix=True).tocsr()
        if matrix.shape != (len(features), len(barcodes)):
            raise ValueError(f"{prefix}: unexpected Matrix Market dimensions")
        if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
            raise ValueError(f"{prefix}: invalid RNA counts")
        subset = matrix[indices].T.tocsr()
    return original_barcodes, subset
