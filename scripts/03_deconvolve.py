#!/usr/bin/env python3
"""Estimate RNA mixture weights from a fixed independent tonsil reference."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits
import yaml

from iliad.deconvolution import SUPPORTED_METHODS, apply_reference, prepare_reference
from iliad.io import spatial_cite_axes, visium_rna
from iliad.reference_io import load_reference


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
RNA = ROOT / "data/processed/rna"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/deconvolution.yaml")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/deconvolution")
    parser.add_argument("--method", choices=SUPPORTED_METHODS)
    parser.add_argument("--nb-dispersion", type=float)
    args = parser.parse_args()

    datasets = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    config = yaml.safe_load(args.config.read_text())
    method = args.method if args.method is not None else config["method"]
    nb_dispersion = (
        args.nb_dispersion if args.nb_dispersion is not None else float(config.get("nb_dispersion", 0.5))
    )
    max_iter = int(config.get("max_iter", 200))
    if method not in SUPPORTED_METHODS:
        sys.exit(f"Unsupported deconvolution method: {method}")

    gene_selection = config.get("gene_selection") or {}
    exclude_technical = bool(gene_selection.get("exclude_technical_genes", False))
    preserve_scale = bool(gene_selection.get("preserve_full_clean_scale", True))
    marker_cfg = gene_selection if gene_selection.get("mode", "all") != "all" else None

    stage = None
    output_dir = args.output_dir
    try:
        reference = load_reference(ROOT, config["reference"])
        cite, sprox = datasets["spatial_cite"], datasets["sprox"]
        cite_path, sprox_path = RAW / cite["archive"], RAW / sprox["archive"]
        with tarfile.open(cite_path, "r:*") as archive:
            _, cite_genes = spatial_cite_axes(archive, cite["rna_sample"])
        gene_sets = {"spatial_cite": cite_genes}
        with tarfile.open(sprox_path, "r:*") as archive:
            for section, sample in sprox["sections"].items():
                _, genes, _ = visium_rna(archive, f"{sample['rna_sample']}_{section}")
                gene_sets[section] = genes

        signature = prepare_reference(
            reference,
            gene_sets,
            exclude_genes=config.get("excluded_genes", ()),
            exclude_technical_genes=exclude_technical,
            marker_selection=marker_cfg,
            preserve_full_clean_scale=preserve_scale,
        )
        mapping = pd.read_csv(RNA / "gene_mapping.csv", dtype=str, keep_default_na=False)
        rna_manifest = json.loads((RNA / "manifest.json").read_text())
        for path in (cite_path, sprox_path):
            if rna_manifest["archives"][path.name] != sha256(path):
                raise ValueError(f"{path.name} differs from the harmonized RNA inputs")

        path = Path(config["reference"]["path"]).expanduser()
        reference_path = path if path.is_absolute() else ROOT / path
        summary = {
            "reference_file": str(config["reference"]["path"]),
            "reference_sha256": sha256(reference_path),
            "reference_format": config["reference"]["format"],
            "reference_rds_member": config["reference"].get("rds_member"),
            "reference_h5ad_options": config["reference"].get("h5ad"),
            "reference_dimensions_genes_by_cell_types": list(reference.shape),
            "cell_types": reference.columns.tolist(),
            "dataset_gene_features": {name: len(genes) for name, genes in gene_sets.items()},
            "exact_reference_gene_overlap": {
                name: len(set(reference.index) & set(genes)) for name, genes in gene_sets.items()
            },
            "harmonized_reference_gene_overlap": {
                name: len({g.replace("-", ".") for g in reference.index}
                          & {g.replace("-", ".") for g in genes})
                for name, genes in gene_sets.items()
            },
            "shared_signature_genes": len(signature.profiles),
            "reference_unmatched_genes": len(signature.unmatched_reference_genes),
            "zero_reference_genes_removed": len(signature.zero_reference_genes),
            "technical_genes_removed": len(signature.technical_genes_removed),
            "excluded_genes": list(config.get("excluded_genes", [])),
            "gene_selection": {
                "mode": signature.marker_selection_mode,
                "exclude_technical_genes": exclude_technical,
                "preserve_full_clean_scale": preserve_scale,
                **{k: v for k, v in gene_selection.items()
                   if k not in ("mode", "exclude_technical_genes", "preserve_full_clean_scale")},
            },
            "ambiguous_gene_groups": signature.ambiguous_genes.to_dict(orient="records"),
            "method": method,
            "nb_dispersion": nb_dispersion if method == "nb_mle" else None,
            "max_iter": max_iter if method in ("poisson_mle", "nb_mle") else None,
            "reference_scaling": (
                "columns sum to one on full clean shared reference prior to marker subsetting"
                if preserve_scale and signature.marker_selection_mode != "all"
                else "each cell-type column sums to one across signature genes"
            ),
            "weight_interpretation": "relative RNA mixture weights, not calibrated cell counts",
            "rna_gene_mapping_sha256": sha256(RNA / "gene_mapping.csv"),
            "rna_archives_sha256": rna_manifest["archives"],
            "sections": {},
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        stage = TemporaryDirectory(prefix=".deconvolution-", dir=output_dir.parent)
        work_dir = Path(stage.name)
        signature.profiles.to_csv(work_dir / "reference_signature.csv.gz", compression="gzip")
        for name, table in signature.mappings.items():
            table.to_csv(work_dir / f"{name}_signature_gene_mapping.csv", index=False)

        for section in gene_sets:
            print(f"Estimating {section} mixture weights ({method})", file=sys.stderr, flush=True)
            basename = "spatial_cite" if section == "spatial_cite" else f"sprox_{section}"
            counts = sparse.load_npz(RNA / f"{basename}_counts.npz").tocsr()
            spots = (RNA / f"{basename}_spots.txt").read_text().splitlines()
            if counts.shape != (len(spots), len(mapping)) or len(spots) != len(set(spots)):
                raise ValueError(f"{section}: harmonized matrix axes are inconsistent")
            original_genes = mapping[section].tolist()
            locations = {gene: index for index, gene in enumerate(original_genes)}
            desired = signature.mappings[section]["spatial_gene"].tolist()
            try:
                columns = [locations[gene] for gene in desired]
            except KeyError as error:
                raise ValueError(f"{section}: signature gene absent from harmonized RNA: {error}") from error

            # The selected signature is fixed across sections. Only RNA counts
            # enter this computation. Work in batches to limit memory usage.
            weights = np.empty((len(spots), len(signature.profiles.columns)))
            zero_signal_spots = []
            batch_size = 512 if method in ("poisson_mle", "nb_mle") else 128
            with threadpool_limits(limits=1, user_api="blas"):
                for start in range(0, len(spots), batch_size):
                    values = counts[start:start + batch_size, columns].toarray()
                    batch_spots = spots[start:start + len(values)]
                    zero_idx = np.flatnonzero(values.sum(axis=1) <= 0)
                    zero_signal_spots.extend(batch_spots[i] for i in zero_idx)
                    batch = pd.DataFrame(
                        values,
                        index=batch_spots,
                        columns=signature.profiles.index,
                    )
                    weights[start:start + len(values)] = apply_reference(
                        signature,
                        batch,
                        method=method,
                        nb_dispersion=nb_dispersion,
                        max_iter=max_iter,
                        zero_signal_policy="uniform",
                    ).to_numpy()
            table = pd.DataFrame(weights, columns=signature.profiles.columns)
            table.insert(0, "spot_id", spots)
            table.to_csv(work_dir / f"{basename}_mixtures.csv", index=False)
            summary["sections"][section] = {
                "spots": len(spots),
                "zero_signature_signal_spots": zero_signal_spots,
                "mean_weights": dict(zip(signature.profiles.columns,
                                         weights.mean(axis=0).tolist(), strict=True)),
                "positive_weight_spots": dict(zip(
                    signature.profiles.columns,
                    (weights > 1e-4).sum(axis=0).astype(int).tolist(),
                    strict=True,
                )),
            }
        (work_dir / "reference_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        for file in work_dir.iterdir():
            if file.name != "reference_summary.json":
                file.replace(output_dir / file.name)
        (work_dir / "reference_summary.json").replace(output_dir / "reference_summary.json")
        print(json.dumps({k: v for k, v in summary.items() if k != "ambiguous_gene_groups"}, indent=2))
    except (OSError, KeyError, ValueError, ImportError) as error:
        sys.exit(f"Deconvolution failed: {error}")
    finally:
        if stage is not None:
            stage.cleanup()


if __name__ == "__main__":
    main()
