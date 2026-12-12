#!/usr/bin/env python3
"""Evaluate B0 on the reusable spatial folds with RNA-derived mixture weights."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

from iliad.eval import evaluate_baseline_cv
from iliad.splits import spot_fingerprint, validate_spatial_folds


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_TRANSFORMS = ("log1p_cp10k", "log1p_raw_adt")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: missing or duplicate column names")
        return reader.fieldnames, list(reader)


def write_csv(path, fieldnames, rows):
    contents = io.StringIO(newline="")
    writer = csv.DictWriter(contents, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(contents.getvalue())
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def transform_targets(raw_y: np.ndarray, protein_umis: np.ndarray, transform: str) -> np.ndarray:
    if transform == "log1p_raw_adt":
        return np.log1p(raw_y)
    if transform == "log1p_cp10k":
        if (protein_umis <= 0).any() or not np.isfinite(protein_umis).all():
            raise ValueError("protein_umis must be positive and finite for log1p_cp10k")
        return np.log1p(raw_y / protein_umis[:, None] * 1e4)
    raise ValueError(f"Unsupported target transform: {transform}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proportions", type=Path, required=True,
                        help="CSV with spot_id and RNA-derived mixture columns.")
    parser.add_argument("--split", type=Path, default=ROOT / "data/processed/splits/spatial_cv.json")
    parser.add_argument("--qc", type=Path, default=ROOT / "data/processed/spatial_cite/spot_qc.csv")
    parser.add_argument("--target-transform", choices=SUPPORTED_TRANSFORMS, default="log1p_cp10k")
    parser.add_argument("--metrics", type=Path,
                        default=ROOT / "results/tables/01_calibration/baseline_cv_metrics.csv")
    parser.add_argument("--predictions", type=Path,
                        default=ROOT / "data/processed/baseline/oof_predictions.csv")
    args = parser.parse_args()
    try:
        split = json.loads(args.split.read_text())
        if split["dataset"] != "spatial_cite" or split["section"] != "liu_tonsil":
            raise ValueError("B0 cross-validation requires the Spatial-CITE-seq training section")
        if len(split["folds"]) != split["n_folds"]:
            raise ValueError("Split manifest fold count does not match its configuration")
        if split["spot_coordinate_sha256"] != spot_fingerprint(split["spots"]):
            raise ValueError("Split manifest spot coordinates do not match their fingerprint")
        spot_ids = [row["spot_id"] for row in split["spots"]]
        coordinates = np.array([[row["x_um"], row["y_um"]] for row in split["spots"]])
        validate_spatial_folds(split["folds"], spot_ids, coordinates, buffer_um=split["buffer_um"])
        features, mixture_rows = read_csv(args.proportions)
        if features[0] != "spot_id" or len(features) < 3:
            raise ValueError("Proportions require spot_id followed by at least two cell-type columns")
        feature_names = features[1:]
        mixtures = {row["spot_id"]: row for row in mixture_rows}
        if len(mixtures) != len(mixture_rows) or set(mixtures) != set(spot_ids):
            raise ValueError("Proportions must contain each retained training spot exactly once")
        x = np.array([[float(mixtures[spot][name]) for name in feature_names] for spot in spot_ids])
        if not np.isfinite(x).all() or (x < 0).any() or not np.allclose(x.sum(axis=1), 1, atol=1e-5, rtol=0):
            raise ValueError("Mixture weights must be finite, nonnegative, and sum to one per spot")

        target_names = ["PD-L2", "CD86", "VCAM1", "ICAM1", "CD23"]
        _, qc_rows = read_csv(args.qc)
        qc_rows = [row for row in qc_rows if row["retained"] == "True"]
        qc = {row["spot_id"]: row for row in qc_rows}
        if len(qc) != len(qc_rows) or set(qc) != set(spot_ids):
            raise ValueError("QC table does not match the split's retained spots")
        qc_records = [
            {"spot_id": spot, "x_um": float(qc[spot]["x_um"]), "y_um": float(qc[spot]["y_um"])}
            for spot in spot_ids
        ]
        if not np.array_equal(
            np.array([[row["x_um"], row["y_um"]] for row in qc_records]), coordinates
        ):
            raise ValueError("QC table coordinates differ from the split manifest")
        raw_y = np.array([[float(qc[spot][target]) for target in target_names] for spot in spot_ids])
        protein_umis = np.array([float(qc[spot]["protein_umis"]) for spot in spot_ids])
        if not np.isfinite(raw_y).all() or (raw_y < 0).any():
            raise ValueError("Protein counts must be nonnegative and finite")

        y = transform_targets(raw_y, protein_umis, args.target_transform)
        metrics, predictions, fold_by_spot = evaluate_baseline_cv(
            spot_ids, x, feature_names, y, target_names, split["folds"], raw_targets=raw_y
        )
        proportion_hash = hashlib.sha256(args.proportions.read_bytes()).hexdigest()
        split_hash = hashlib.sha256(args.split.read_bytes()).hexdigest()
        qc_hash = hashlib.sha256(args.qc.read_bytes()).hexdigest()
        for row in metrics:
            row["model"] = "cell_type_ols"
            row["target_transform"] = args.target_transform
            row["proportions_sha256"] = proportion_hash
            row["split_manifest_sha256"] = split_hash
            row["qc_table_sha256"] = qc_hash
            row["spot_coordinate_sha256"] = split["spot_coordinate_sha256"]

        prediction_rows = [
            {"spot_id": spot, "fold": int(fold_by_spot[index]), "target": target,
             "observed": y[index, col], "predicted": predictions[index, col],
             "target_transform": args.target_transform}
            for index, spot in enumerate(spot_ids)
            for col, target in enumerate(target_names)
        ]
        write_csv(args.metrics, list(metrics[0]), metrics)
        write_csv(args.predictions, list(prediction_rows[0]), prediction_rows)
        print(f"Wrote {args.metrics} and {args.predictions}")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Baseline failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
