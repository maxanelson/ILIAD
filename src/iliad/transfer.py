"""Zero-shot external transfer evaluation on Sprox-seq PLA protein & proximity data."""

from collections import defaultdict
import csv
from pathlib import Path
import tarfile

import numpy as np
import pandas as pd

from iliad.io import member_text, visium_barcode


# Mapping from canonical ILIAD target name to Sprox-seq PLA protein name.
SPROX_TARGET_NAMES = {
    "PD-L2": "PDL2",
    "CD86": "CD86",
    "VCAM1": "VCAM1",
    "ICAM1": "ICAM1",
    "CD23": "CD23",
}

# Canonical ligand-receptor proximity pairs in Sprox-seq (Wang et al., 2026).
CANONICAL_PROXIMITY_PAIRS = (
    ("VCAM1", "VCAM1", "ITGA4"),
    ("VCAM1", "VCAM1", "CD29"),
    ("ICAM1", "ICAM1", "LFA1"),
    ("ICAM1", "ICAM1", "CD11a"),
    ("CD23", "CD23", "CD21"),
    ("CD86", "CD86", "CD28"),
    ("PD-L2", "PDL2", "CD279"),
)


def parse_pla_pair(label: str, probe_config: dict) -> tuple[str, str] | None:
    """Apply verified Sprox-seq probe corrections and return cleaned (left, right) names."""
    left, sep, right = label.partition(":")
    if not sep or not left or not right or ":" in right:
        raise ValueError(f"Invalid PLA pair label {label!r}")
    left = probe_config["left_probe_corrections"].get(left, left)
    if left.endswith("_B") or right.endswith("_A"):
        return None
    left, right = left.removesuffix("_A"), right.removesuffix("_B")
    excluded = set(probe_config["excluded_probes"])
    if left in excluded or right in excluded:
        return None
    return left, right


def load_sprox_pla(
    archive_path: Path,
    section: str,
    section_config: dict,
    probe_config: dict,
    spot_ids: list[str],
) -> dict:
    """Load Sprox-seq single-protein PLA abundance, canonical proximity pairs, and Visium coordinates.

    Sprox-seq protein labels are loaded strictly for external evaluation and must
    never enter model fitting, gene selection, or calibration.
    """
    norm_spots = [visium_barcode(s) for s in spot_ids]
    spot_lookup = {s: i for i, s in enumerate(norm_spots)}
    n_spots = len(spot_ids)

    with tarfile.open(archive_path, "r:*") as archive:
        # 1. Visium array coordinates for spatial block-bootstrap CIs
        prefix = f"{section_config['rna_sample']}_{section}"
        coords = np.full((n_spots, 2), np.nan, dtype=float)
        with member_text(archive, f"{prefix}_tissue_positions.csv.gz") as stream:
            for row in csv.DictReader(stream):
                bc = visium_barcode(row["barcode"])
                if bc in spot_lookup:
                    coords[spot_lookup[bc]] = [float(row["array_row"]), float(row["array_col"])]
        if not np.isfinite(coords).all():
            raise ValueError(f"{section}: missing Visium tissue_positions for some spots")

        # 2. PLA pair count matrix (rows = PLA_pair, columns = spot barcodes)
        protein_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(n_spots, dtype=float))
        pair_counts: dict[tuple[str, str], np.ndarray] = defaultdict(lambda: np.zeros(n_spots, dtype=float))
        total_valid_pairs = np.zeros(n_spots, dtype=float)

        pattern = f"{section_config['pla_sample']}_{section}-PLA_count_matrix.txt.gz"
        with member_text(archive, pattern) as stream:
            header = [field.strip('"') for field in next(stream).rstrip("\r\n").split("\t")]
            barcodes = [visium_barcode(b) for b in header[1:]]
            bc_idx = {b: i for i, b in enumerate(barcodes)}
            try:
                col_order = np.array([bc_idx[s] for s in norm_spots], dtype=int)
            except KeyError as error:
                raise ValueError(f"{section}: RNA spot missing from PLA matrix: {error}") from error

            for line in stream:
                label_raw, rest = line.rstrip("\r\n").split("\t", 1)
                parsed = parse_pla_pair(label_raw.strip('"'), probe_config)
                if parsed is None:
                    continue
                vals = np.fromstring(rest, sep="\t")[col_order]
                if len(vals) != n_spots or not np.isfinite(vals).all() or (vals < 0).any():
                    raise ValueError(f"{section}: invalid PLA counts for {label_raw}")
                left, right = parsed
                total_valid_pairs += vals
                protein_counts[left] += vals
                protein_counts[right] += vals
                key = tuple(sorted((left, right)))
                pair_counts[key] += vals

    proteins = sorted(protein_counts)
    protein_matrix = np.column_stack([protein_counts[p] for p in proteins])
    endpoint_totals = protein_matrix.sum(axis=1)
    if (endpoint_totals <= 0).any():
        raise ValueError(f"{section}: found spots with zero valid PLA counts")
    protein_df_raw = pd.DataFrame(protein_matrix, index=spot_ids, columns=proteins)
    protein_df_cp10k = pd.DataFrame(
        np.log1p(protein_matrix / endpoint_totals[:, None] * 1e4),
        index=spot_ids,
        columns=proteins,
    )

    prox_raw = {}
    prox_cp10k = {}
    for target_name, p_a, p_b in CANONICAL_PROXIMITY_PAIRS:
        key = tuple(sorted((p_a, p_b)))
        arr = pair_counts.get(key, np.zeros(n_spots, dtype=float))
        col_name = f"{p_a}:{p_b}"
        prox_raw[col_name] = arr
        prox_cp10k[col_name] = np.log1p(arr / np.maximum(total_valid_pairs, 1.0) * 1e4)

    return {
        "section": section,
        "donor_group": section_config["donor_group"],
        "spot_ids": spot_ids,
        "coords": coords,
        "protein_raw": protein_df_raw,
        "protein_log1p_cp10k": protein_df_cp10k,
        "proximity_raw": pd.DataFrame(prox_raw, index=spot_ids),
        "proximity_log1p_cp10k": pd.DataFrame(prox_cp10k, index=spot_ids),
        "total_valid_pla_pairs": total_valid_pairs,
    }


def align_unsupervised_rna(
    rna_target: np.ndarray,
    rna_train_ref: np.ndarray,
    *,
    nonnegative: bool = False,
) -> np.ndarray:
    """Unsupervised per-section RNA moment alignment (uses RNA only, zero protein labels).

    Aligns target-section log1p(CP10K) gene distributions to match the training
    section's per-gene scale across platforms (e.g. 55 um Visium -> 25 um DBiT-seq).
    """
    x_tgt = np.asarray(rna_target, dtype=float)
    x_ref = np.asarray(rna_train_ref, dtype=float)
    if x_tgt.shape[1] != x_ref.shape[1]:
        raise ValueError("Target and reference RNA must share identical gene columns")
    if nonnegative:
        ref_mean = x_ref.mean(axis=0)
        tgt_mean = x_tgt.mean(axis=0)
        ratio = np.where(tgt_mean > 1e-6, ref_mean / np.maximum(tgt_mean, 1e-6), 1.0)
        ratio = np.clip(ratio, 0.1, 10.0)
        return np.maximum(x_tgt * ratio[None, :], 0.0)
    ref_mean = x_ref.mean(axis=0)
    ref_std = x_ref.std(axis=0)
    tgt_mean = x_tgt.mean(axis=0)
    tgt_std = x_tgt.std(axis=0)
    scaled = np.where(
        tgt_std[None, :] > 1e-6,
        (x_tgt - tgt_mean[None, :]) / np.where(tgt_std[None, :] > 1e-6, tgt_std[None, :], 1.0) * ref_std[None, :] + ref_mean[None, :],
        ref_mean[None, :],
    )
    return scaled


def make_visium_spatial_blocks(coords: np.ndarray, n_grid: int = 5) -> np.ndarray:
    """Partition a Visium section into ~n_grid x n_grid 2D spatial blocks for block bootstrap."""
    c = np.asarray(coords, dtype=float)
    x_edges = np.linspace(c[:, 0].min(), c[:, 0].max() + 1e-6, n_grid + 1)
    y_edges = np.linspace(c[:, 1].min(), c[:, 1].max() + 1e-6, n_grid + 1)
    bx = np.clip(np.digitize(c[:, 0], x_edges) - 1, 0, n_grid - 1)
    by = np.clip(np.digitize(c[:, 1], y_edges) - 1, 0, n_grid - 1)
    return bx * n_grid + by
