#!/usr/bin/env python3
"""Run Phase 3 core models (B0, ElasticNet, KernelEN, iNMF) across all spatial splits + target-gene ablation."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from iliad.deconvolution import EXCLUDED_TARGET_GENES
from iliad.eval import evaluate_baseline_cv, evaluate_multimodal_cv
from iliad.models.elastic_net import CellTypeElasticNet, KernelElasticNet
from iliad.models.inmf import CellTypeINMFModel
from iliad.preprocessing import normalize_rna_log1p_cp10k


ROOT = Path(__file__).resolve().parents[1]


def load_training_bundle(root: Path, split_path: Path, target_transform: str = "log1p_cp10k"):
    split = json.loads(split_path.read_text())
    spot_ids = [row["spot_id"] for row in split["spots"]]
    coords = np.array([[row["x_um"], row["y_um"]] for row in split["spots"]], dtype=float)

    mix_df = pd.read_csv(root / "data/processed/deconvolution/spatial_cite_mixtures.csv").set_index("spot_id")
    ct_names = list(mix_df.columns)
    ct = mix_df.loc[spot_ids, ct_names].to_numpy(dtype=float)

    qc_df = pd.read_csv(root / "data/processed/spatial_cite/spot_qc.csv").set_index("spot_id").loc[spot_ids]
    target_names = ["PD-L2", "CD86", "VCAM1", "ICAM1", "CD23"]
    raw_y = qc_df[target_names].to_numpy(dtype=float)
    protein_umis = qc_df["protein_umis"].to_numpy(dtype=float)
    if target_transform == "log1p_cp10k":
        y = np.log1p(raw_y / protein_umis[:, None] * 1e4)
    elif target_transform == "log1p_raw_adt":
        y = np.log1p(raw_y)
    else:
        raise ValueError(f"Unsupported target_transform: {target_transform}")

    rna_spots = (root / "data/processed/rna/spatial_cite_spots.txt").read_text().splitlines()
    rna_idx = {s: i for i, s in enumerate(rna_spots)}
    rna_order = [rna_idx[s] for s in spot_ids]
    rna_counts = sparse.load_npz(root / "data/processed/rna/spatial_cite_counts.npz").tocsr()[rna_order]
    gene_mapping = pd.read_csv(root / "data/processed/rna/gene_mapping.csv", dtype=str, keep_default_na=False)
    gene_names = gene_mapping["gene"].tolist()
    rna_log1p = normalize_rna_log1p_cp10k(rna_counts)

    return {
        "split": split,
        "spot_ids": spot_ids,
        "coords": coords,
        "ct": ct,
        "ct_names": ct_names,
        "rna_log1p": rna_log1p,
        "gene_names": gene_names,
        "y": y,
        "raw_y": raw_y,
        "target_names": target_names,
    }


def run_phase3_suite(root: Path, config: dict):
    target_transform = config["target_transform"]
    seed = int(config["random_seed"])
    inner_cv = int(config["inner_cv_folds"])
    prep = config["preprocessing"]
    mcfg = config["models"]

    all_metric_rows = []
    ablation_rows = []
    inmf_gene_rows = []

    for split_name, rel_path in config["splits"].items():
        split_path = root / rel_path
        print(f"\n=== Evaluating split: {split_name} ({rel_path}) ===", file=sys.stderr, flush=True)
        bundle = load_training_bundle(root, split_path, target_transform=target_transform)
        folds = bundle["split"]["folds"]
        inner_blk = float(min(300.0, bundle["split"]["block_size_um"]))

        # 1. Baseline B0 (Cell-Type OLS)
        b0_metrics, _, _ = evaluate_baseline_cv(
            bundle["spot_ids"], bundle["ct"], bundle["ct_names"],
            bundle["y"], bundle["target_names"], folds, raw_targets=bundle["raw_y"],
        )
        b0_lookup = {
            (r["scope"], str(r["fold"]), r["target"]): r for r in b0_metrics
        }
        for r in b0_metrics:
            all_metric_rows.append({
                "split": split_name,
                "model": "B0_cell_type_ols",
                "target_genes_excluded": True,
                **r,
                "delta_r2_vs_b0": 0.0,
                "delta_pearson_vs_b0": 0.0,
                "target_transform": target_transform,
            })

        # 2. Core Models (with all shared RNA genes)
        model_specs = {
            "M1_elastic_net": lambda excl=(): CellTypeElasticNet(
                n_hvg=prep["n_hvg"],
                min_spots_expressed=prep["min_spots_expressed"],
                exclude_genes=excl,
                l1_ratios=mcfg["elastic_net"]["l1_ratios"],
                n_alphas=mcfg["elastic_net"]["n_alphas"],
                inner_cv_folds=inner_cv,
                max_iter=mcfg["elastic_net"]["max_iter"],
                random_state=seed,
            ),
            "M2_kernel_elastic_net": lambda excl=(): KernelElasticNet(
                n_hvg=prep["n_hvg"],
                min_spots_expressed=prep["min_spots_expressed"],
                exclude_genes=excl,
                n_pca=mcfg["kernel_elastic_net"]["n_pca"],
                n_components=mcfg["kernel_elastic_net"]["n_components"],
                gamma_multipliers=mcfg["kernel_elastic_net"]["gamma_multipliers"],
                l1_ratios=mcfg["kernel_elastic_net"]["l1_ratios"],
                n_alphas=mcfg["kernel_elastic_net"]["n_alphas"],
                inner_cv_folds=inner_cv,
                max_iter=mcfg["kernel_elastic_net"]["max_iter"],
                random_state=seed,
            ),
            "M3_inmf_elastic_net": lambda excl=(): CellTypeINMFModel(
                n_factors=mcfg["inmf"]["n_factors"],
                n_niches=mcfg["inmf"]["n_niches"],
                lam=mcfg["inmf"]["lam"],
                n_hvg=mcfg["inmf"]["n_hvg"],
                min_spots_expressed=prep["min_spots_expressed"],
                exclude_genes=excl,
                inmf_max_iter=mcfg["inmf"]["max_iter"],
                l1_ratios=mcfg["inmf"]["l1_ratios"],
                n_alphas=mcfg["inmf"]["n_alphas"],
                inner_cv_folds=inner_cv,
                en_max_iter=mcfg["inmf"]["en_max_iter"],
                random_state=seed,
            ),
        }

        for mname, factory_fn in model_specs.items():
            print(f"  Running {mname} ...", file=sys.stderr, flush=True)
            metrics, preds, fold_map, fitted = evaluate_multimodal_cv(
                lambda f=factory_fn: f(excl=()),
                bundle["spot_ids"], bundle["ct"], bundle["ct_names"],
                bundle["rna_log1p"], bundle["gene_names"],
                bundle["y"], bundle["target_names"], folds,
                coordinates_um=bundle["coords"], inner_block_size_um=inner_blk,
                raw_targets=bundle["raw_y"],
            )
            for r in metrics:
                ref_row = b0_lookup[(r["scope"], str(r["fold"]), r["target"])]
                all_metric_rows.append({
                    "split": split_name,
                    "model": mname,
                    "target_genes_excluded": False,
                    **r,
                    "delta_r2_vs_b0": (
                        float(r["r2"] - ref_row["r2"])
                        if r["scope"] != "fold_sd" else float("nan")
                    ),
                    "delta_pearson_vs_b0": (
                        float(r["pearson"] - ref_row["pearson"])
                        if r["scope"] != "fold_sd" else float("nan")
                    ),
                    "target_transform": target_transform,
                })

            # Save OOF predictions on the primary split for downstream plotting/auditing
            if split_name == "primary_2d_500um":
                out_pred = root / f"data/processed/phase3/{mname}_oof_predictions.csv"
                out_pred.parent.mkdir(parents=True, exist_ok=True)
                pred_rows = [
                    {
                        "spot_id": spot,
                        "fold": int(fold_map[i]),
                        "target": t,
                        "observed": bundle["y"][i, c],
                        "predicted": preds[i, c],
                    }
                    for i, spot in enumerate(bundle["spot_ids"])
                    for c, t in enumerate(bundle["target_names"])
                ]
                pd.DataFrame(pred_rows).to_csv(out_pred, index=False)

                # Extract interpretable shared iNMF factor top genes on primary split (fold 0)
                if mname == "M3_inmf_elastic_net":
                    imp = fitted[0].feature_importance()
                    top_genes = fitted[0].top_factor_genes(top_n=10)
                    for target, fweights in imp.items():
                        for fname, coef in sorted(fweights.items(), key=lambda kv: -abs(kv[1]))[:5]:
                            inmf_gene_rows.append({
                                "split": split_name,
                                "fold": 0,
                                "target": target,
                                "factor": fname,
                                "en_coef": round(coef, 4),
                                "top_shared_genes": ", ".join(g for g, _ in top_genes[fname]),
                            })

        # 3. Target-gene ablation on the primary split (exclude PDCD1LG2, CD86, VCAM1, ICAM1, FCER2)
        if split_name == "primary_2d_500um":
            print("  Running target-gene ablation (excluding all 5 cis target genes) ...", file=sys.stderr, flush=True)
            for mname, factory_fn in model_specs.items():
                metrics_ab, _, _, _ = evaluate_multimodal_cv(
                    lambda f=factory_fn: f(excl=EXCLUDED_TARGET_GENES),
                    bundle["spot_ids"], bundle["ct"], bundle["ct_names"],
                    bundle["rna_log1p"], bundle["gene_names"],
                    bundle["y"], bundle["target_names"], folds,
                    coordinates_um=bundle["coords"], inner_block_size_um=inner_blk,
                    raw_targets=bundle["raw_y"],
                )
                for r in metrics_ab:
                    if r["scope"] in ("pooled_oof", "fold_mean"):
                        ref_row = b0_lookup[(r["scope"], str(r["fold"]), r["target"])]
                        ablation_rows.append({
                            "split": split_name,
                            "model": mname,
                            "target_genes_excluded": True,
                            **r,
                            "delta_r2_vs_b0": float(r["r2"] - ref_row["r2"]),
                            "delta_pearson_vs_b0": float(r["pearson"] - ref_row["pearson"]),
                            "target_transform": target_transform,
                        })

    return pd.DataFrame(all_metric_rows), pd.DataFrame(ablation_rows), pd.DataFrame(inmf_gene_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/experiments.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    metrics_df, ablation_df, inmf_df = run_phase3_suite(ROOT, config)
    out_dir = ROOT / "results/tables/02_aim1_spatial_cite"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(out_dir / "phase3_cv_metrics.csv", index=False)
    ablation_df.to_csv(out_dir / "phase3_target_gene_ablation.csv", index=False)
    inmf_df.to_csv(out_dir / "phase3_inmf_top_genes.csv", index=False)

    print("\n=== PRIMARY SPLIT (2D 500um / 150um buffer) — POOLED OOF R² (ΔR² vs B0) ===")
    prim = metrics_df[(metrics_df["split"] == "primary_2d_500um") & (metrics_df["scope"] == "pooled_oof")]
    piv = prim.pivot(index="model", columns="target", values="r2")[["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]]
    print(piv.round(4).to_string())

    print("\n=== PRIMARY SPLIT — POOLED OOF PEARSON r ===")
    piv_r = prim.pivot(index="model", columns="target", values="pearson")[["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]]
    print(piv_r.round(4).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
