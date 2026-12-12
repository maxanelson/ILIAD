#!/usr/bin/env python3
"""Prepare Spatial-CITE-seq QC and one reusable spatial CV manifest."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import yaml

from iliad.prepare import prepare_spatial_cite
from iliad.splits import SUPPORTED_STRATEGIES, create_spatial_folds, spot_fingerprint


ROOT = Path(__file__).resolve().parents[1]


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(text)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantiles(values):
    values = np.asarray(values)
    return {
        key: float(value) for key, value in zip(
            ("min", "p05", "median", "p95", "max"),
            np.quantile(values, [0, .05, .5, .95, 1]),
            strict=True,
        )
    }


def _grid_adjacency(grid_coords: np.ndarray) -> sparse.csr_matrix:
    pairs = cKDTree(grid_coords).query_pairs(r=1.01)
    rows, cols = [], []
    for i, j in pairs:
        rows.extend((i, j))
        cols.extend((j, i))
    return sparse.csr_matrix(
        (np.ones(len(rows), dtype=float), (rows, cols)),
        shape=(len(grid_coords), len(grid_coords)),
    )


def _morans_i(values: np.ndarray, adjacency: sparse.csr_matrix) -> float:
    centered = values - values.mean()
    denom = float(np.dot(centered, centered))
    total_weight = float(adjacency.sum())
    if denom <= 0 or total_weight <= 0:
        return float("nan")
    num = float(centered @ (adjacency @ centered))
    return (len(values) / total_weight) * (num / denom)


def _poisson_r2_ceiling(raw_counts: np.ndarray) -> float:
    log_vals = np.log1p(raw_counts)
    total_var = float(np.var(log_vals))
    if total_var <= 0:
        return 0.0
    # Delta-method approximation of E[Var(log(1 + Y) | mu)] for Poisson(mu).
    noise_var = float(np.mean(raw_counts / (raw_counts + 1.0) ** 2))
    return max(0.0, 1.0 - noise_var / total_var)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--block-size-um", type=float)
    parser.add_argument("--buffer-um", type=float)
    parser.add_argument("--strategy", choices=SUPPORTED_STRATEGIES)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    datasets = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    ligands = yaml.safe_load((ROOT / "configs/ligands.yaml").read_text())
    split_plan = json.loads((ROOT / "configs/split_plan.json").read_text())
    cv_config = split_plan["cross_validation"]
    block_size = args.block_size_um if args.block_size_um is not None else cv_config["block_size_um"]
    buffer_size = args.buffer_um if args.buffer_um is not None else cv_config["buffer_um"]
    strategy = args.strategy if args.strategy is not None else cv_config.get("strategy", "buffered_2d_spatial_blocks")
    seed = args.seed if args.seed is not None else cv_config["random_seed"]
    training = datasets["spatial_cite"]
    archive = args.data_dir / training["archive"]

    try:
        records, mapping = prepare_spatial_cite(
            archive, training, ligands["transfer_candidates"]
        )
        retained = [row for row in records if row["retained"]]
        ids = [row["spot_id"] for row in retained]
        coordinates = np.array([[row["x_um"], row["y_um"]] for row in retained])
        grid_coords = np.array([[row["x_grid"], row["y_grid"]] for row in retained], dtype=float)
        adjacency = _grid_adjacency(grid_coords)
        protein_totals = np.array([row["protein_umis"] for row in retained], dtype=float)

        folds = create_spatial_folds(
            ids, coordinates,
            block_size_um=block_size,
            buffer_um=buffer_size,
            n_folds=cv_config["n_folds"],
            random_seed=seed,
            strategy=strategy,
        )
        split = {
            "schema_version": 2,
            "dataset": "spatial_cite",
            "section": training["section"],
            "archive": training["archive"],
            "archive_sha256": file_sha256(archive),
            "spot_coordinate_sha256": spot_fingerprint(retained),
            "spot_pitch_um": training["spot_pitch_um"],
            "coordinate_units": "micrometers",
            "coordinate_origin": "minimum observed grid index of paired spots",
            "scale_assumption": cv_config["coordinate_assumption"],
            "spot_selection": "paired RNA and ADT, both total counts > 0",
            "strategy": strategy,
            "block_size_um": block_size,
            "buffer_um": buffer_size,
            "buffer_distance": "Euclidean between pixel centers; exclude distance <= buffer",
            "random_seed": seed,
            "n_folds": len(folds),
            "external_evaluation": split_plan["external_evaluation"],
            "spots": [
                {key: row[key] for key in ("spot_id", "x_grid", "y_grid", "x_um", "y_um")}
                for row in retained
            ],
            "folds": folds,
        }
        target_summaries = {}
        for target in mapping:
            raw_vals = np.array([row[target] for row in retained], dtype=float)
            cp10k_vals = np.log1p(raw_vals / protein_totals * 1e4)
            target_summaries[target] = {
                "adt_label": mapping[target][0],
                "nonzero_spots": int(np.count_nonzero(raw_vals > 0)),
                "raw_counts": quantiles(raw_vals),
                "log1p_cp10k": quantiles(cp10k_vals),
                "poisson_r2_ceiling_log1p_raw": round(_poisson_r2_ceiling(raw_vals), 4),
                "morans_i_log1p_raw": round(_morans_i(np.log1p(raw_vals), adjacency), 4),
                "morans_i_log1p_cp10k": round(_morans_i(cp10k_vals, adjacency), 4),
            }

        summary = {
            "dataset": "spatial_cite",
            "paired_spots": len(records),
            "retained_spots": len(retained),
            "selection": split["spot_selection"],
            "spot_pitch_um": training["spot_pitch_um"],
            "split_strategy": strategy,
            "rna_umis": quantiles([row["rna_umis"] for row in retained]),
            "detected_genes": quantiles([row["detected_genes"] for row in retained]),
            "protein_umis": quantiles(protein_totals),
            "targets": target_summaries,
            "fold_sizes": [
                {"fold": fold["fold"], "train": len(fold["train"]),
                 "validation": len(fold["validation"]), "buffer_excluded": len(fold["buffer_excluded"])}
                for fold in folds
            ],
        }
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=True)
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
        atomic_write(output / "spatial_cite/spot_qc.csv", buffer.getvalue())
        atomic_write(output / "spatial_cite/qc_summary.json", json.dumps(summary, indent=2) + "\n")
        atomic_write(output / "splits/spatial_cv.json", json.dumps(split, indent=2) + "\n")

        # Also materialize any pre-registered sensitivity / stress-test split manifests.
        for sens_name, sens_cfg in split_plan.get("sensitivity_splits", {}).items():
            sens_folds = create_spatial_folds(
                ids,
                coordinates,
                block_size_um=sens_cfg["block_size_um"],
                buffer_um=sens_cfg["buffer_um"],
                n_folds=sens_cfg["n_folds"],
                random_seed=sens_cfg["random_seed"],
                strategy=sens_cfg["strategy"],
            )
            sens_split = {
                **split,
                "split_name": sens_name,
                "strategy": sens_cfg["strategy"],
                "block_size_um": sens_cfg["block_size_um"],
                "buffer_um": sens_cfg["buffer_um"],
                "random_seed": sens_cfg["random_seed"],
                "n_folds": len(sens_folds),
                "folds": sens_folds,
            }
            sens_path = ROOT / sens_cfg["manifest_path"]
            atomic_write(sens_path, json.dumps(sens_split, indent=2) + "\n")
            summary.setdefault("sensitivity_splits", {})[sens_name] = [
                {"fold": fold["fold"], "train": len(fold["train"]),
                 "validation": len(fold["validation"]), "buffer_excluded": len(fold["buffer_excluded"])}
                for fold in sens_folds
            ]
        atomic_write(output / "spatial_cite/qc_summary.json", json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
