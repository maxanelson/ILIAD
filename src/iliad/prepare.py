"""Prepare paired Spatial-CITE-seq spot QC and the shared target table."""

import csv
from pathlib import Path
import re
import tarfile

import numpy as np

from iliad.io import member_text, spatial_cite_axes
from iliad.qc import match_candidates, unique_spots


def _read_counts(archive, sample, requested_features=None):
    """Stream spot-by-feature count rows and summarize without densifying RNA."""
    spot_ids, features = spatial_cite_axes(archive, sample)
    if len(features) != len(set(features)):
        raise ValueError(f"{sample}: duplicate feature IDs")
    if requested_features is not None:
        missing = set(requested_features) - set(features)
        if missing:
            raise ValueError(f"{sample}: requested features missing: {sorted(missing)}")
        indices = np.array([features.index(feature) for feature in requested_features])
    else:
        indices = np.array([], dtype=int)

    totals, detected, selected, seen = {}, {}, {}, []
    with member_text(archive, f"{sample}_*.tsv*") as stream:
        header = next(stream).rstrip("\r\n").split("\t")
        # The GEO count files used here are spot-by-feature.
        if header[1:] != features:
            raise ValueError(f"{sample}: expected the deposited spot-by-feature matrix")
        for line in stream:
            row = line.rstrip("\r\n").split("\t", 1)
            if len(row) != 2:
                raise ValueError(f"{sample}: malformed count row")
            spot = next(csv.reader([row[0]], delimiter="\t"))[0]
            values = np.fromstring(row[1], sep="\t")
            if (len(values) != len(features) or not np.isfinite(values).all()
                    or (values < 0).any() or (values != np.floor(values)).any()):
                raise ValueError(f"{sample}: invalid counts at {spot}")
            totals[spot] = int(values.sum())
            detected[spot] = int(np.count_nonzero(values))
            selected[spot] = values[indices].astype(np.int64).tolist()
            seen.append(spot)
    unique_spots(seen, sample)
    if seen != spot_ids:
        raise ValueError(f"{sample}: count row order differs from its inspected spot IDs")
    return totals, detected, selected


def prepare_spatial_cite(archive_path: Path, config: dict, candidates: dict):
    """Create per-spot QC and raw candidate counts from the deposited matrices."""
    with tarfile.open(archive_path, "r:*") as archive:
        rna_spots, _ = spatial_cite_axes(archive, config["rna_sample"])
        protein_spots, panel = spatial_cite_axes(archive, config["protein_sample"])
        mapping = match_candidates(panel, candidates)
        ambiguous = {name: labels for name, labels in mapping.items() if len(labels) != 1}
        if ambiguous:
            raise ValueError(f"Each candidate must have exactly one ADT label: {ambiguous}")
        target_names = list(candidates)
        target_labels = [mapping[name][0] for name in target_names]
        rna_total, rna_detected, _ = _read_counts(archive, config["rna_sample"])
        protein_total, _, protein_values = _read_counts(
            archive, config["protein_sample"], target_labels
        )

    rna_ids = unique_spots(rna_spots, config["rna_sample"])
    protein_ids = unique_spots(protein_spots, config["protein_sample"])
    paired = rna_ids & protein_ids
    if not paired:
        raise ValueError("No paired spatial RNA and protein spots")
    grid = {}
    for spot in paired:
        match = re.fullmatch(r"(\d+)[xX](\d+)", spot)
        if not match:
            raise ValueError(f"Cannot parse pixel coordinate {spot!r}")
        grid[spot] = tuple(map(int, match.groups()))
    x_origin = min(position[0] for position in grid.values())
    y_origin = min(position[1] for position in grid.values())
    pitch = config["spot_pitch_um"]
    if not np.isfinite(pitch) or pitch <= 0:
        raise ValueError("spot_pitch_um must be positive and finite")

    records = []
    for spot in sorted(paired):
        x, y = grid[spot]
        record = {
            "spot_id": spot,
            "x_grid": x,
            "y_grid": y,
            "x_um": (x - x_origin) * pitch,
            "y_um": (y - y_origin) * pitch,
            "rna_umis": rna_total[spot],
            "detected_genes": rna_detected[spot],
            "protein_umis": protein_total[spot],
            "retained": rna_total[spot] > 0 and protein_total[spot] > 0,
        }
        record.update(dict(zip(target_names, protein_values[spot], strict=True)))
        records.append(record)
    return records, mapping
