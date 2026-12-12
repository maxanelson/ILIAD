#!/usr/bin/env python3
"""Train frozen Aim 1 models on full Spatial-CITE-seq and evaluate zero-shot transfer on Sprox-seq."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from iliad.eval import block_bootstrap_ci, compute_spatial_inner_groups
from iliad.models.baseline import CellTypeBaseline
from iliad.models.elastic_net import CellTypeElasticNet, KernelElasticNet
from iliad.models.inmf import CellTypeINMFModel
from iliad.preprocessing import normalize_rna_log1p_cp10k
from iliad.transfer import (
    CANONICAL_PROXIMITY_PAIRS,
    SPROX_TARGET_NAMES,
    align_unsupervised_rna,
    load_sprox_pla,
    make_visium_spatial_blocks,
)


ROOT = Path(__file__).resolve().parents[1]


def load_full_spatial_cite(root: Path, target_transform: str = "log1p_cp10k"):
    qc = pd.read_csv(root / "data/processed/spatial_cite/spot_qc.csv")
    qc = qc[qc["retained"]].reset_index(drop=True)
    spot_ids = qc["spot_id"].tolist()
    coords = qc[["x_um", "y_um"]].to_numpy(dtype=float)

    mix = pd.read_csv(root / "data/processed/deconvolution/spatial_cite_mixtures.csv").set_index("spot_id")
    ct_names = list(mix.columns)
    ct = mix.loc[spot_ids, ct_names].to_numpy(dtype=float)

    target_names = ["PD-L2", "CD86", "VCAM1", "ICAM1", "CD23"]
    raw_y = qc[target_names].to_numpy(dtype=float)
    protein_umis = qc["protein_umis"].to_numpy(dtype=float)
    y = (
        np.log1p(raw_y / protein_umis[:, None] * 1e4)
        if target_transform == "log1p_cp10k"
        else np.log1p(raw_y)
    )

    rna_spots = (root / "data/processed/rna/spatial_cite_spots.txt").read_text().splitlines()
    rna_idx = {s: i for i, s in enumerate(rna_spots)}
    rna_counts = sparse.load_npz(root / "data/processed/rna/spatial_cite_counts.npz").tocsr()[
        [rna_idx[s] for s in spot_ids]
    ]
    gene_names = pd.read_csv(root / "data/processed/rna/gene_mapping.csv", dtype=str, keep_default_na=False)[
        "gene"
    ].tolist()
    rna_log1p = normalize_rna_log1p_cp10k(rna_counts)
    return {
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


def load_sprox_section_inputs(root: Path, section: str, ct_names: list[str]):
    spots = (root / f"data/processed/rna/sprox_{section}_spots.txt").read_text().splitlines()
    mix = pd.read_csv(root / f"data/processed/deconvolution/sprox_{section}_mixtures.csv").set_index("spot_id")
    ct = mix.loc[spots, ct_names].to_numpy(dtype=float)
    counts = sparse.load_npz(root / f"data/processed/rna/sprox_{section}_counts.npz").tocsr()
    rna_log1p = normalize_rna_log1p_cp10k(counts)
    return spots, ct, rna_log1p


def fit_frozen_aim1_models(train_data: dict, exp_cfg: dict):
    seed = int(exp_cfg["random_seed"])
    inner_cv = int(exp_cfg["inner_cv_folds"])
    prep = exp_cfg["preprocessing"]
    mcfg = exp_cfg["models"]
    inner_groups = compute_spatial_inner_groups(train_data["coords"], block_size_um=500.0)

    models = {}
    print("Fitting frozen B0_cell_type_ols on full Spatial-CITE-seq ...", file=sys.stderr, flush=True)
    models["B0_cell_type_ols"] = CellTypeBaseline().fit(
        train_data["ct"],
        train_data["y"],
        feature_names=train_data["ct_names"],
        target_names=train_data["target_names"],
    )

    print("Fitting frozen M1_elastic_net on full Spatial-CITE-seq ...", file=sys.stderr, flush=True)
    models["M1_elastic_net"] = CellTypeElasticNet(
        n_hvg=prep["n_hvg"],
        min_spots_expressed=prep["min_spots_expressed"],
        l1_ratios=mcfg["elastic_net"]["l1_ratios"],
        n_alphas=mcfg["elastic_net"]["n_alphas"],
        inner_cv_folds=inner_cv,
        max_iter=mcfg["elastic_net"]["max_iter"],
        random_state=seed,
    ).fit(
        train_data["ct"], train_data["rna_log1p"], train_data["y"],
        cell_type_names=train_data["ct_names"],
        gene_names=train_data["gene_names"],
        target_names=train_data["target_names"],
        inner_groups=inner_groups,
    )

    print("Fitting frozen M2_kernel_elastic_net on full Spatial-CITE-seq ...", file=sys.stderr, flush=True)
    models["M2_kernel_elastic_net"] = KernelElasticNet(
        n_hvg=prep["n_hvg"],
        min_spots_expressed=prep["min_spots_expressed"],
        n_pca=mcfg["kernel_elastic_net"]["n_pca"],
        n_components=mcfg["kernel_elastic_net"]["n_components"],
        gamma_multipliers=mcfg["kernel_elastic_net"]["gamma_multipliers"],
        l1_ratios=mcfg["kernel_elastic_net"]["l1_ratios"],
        n_alphas=mcfg["kernel_elastic_net"]["n_alphas"],
        inner_cv_folds=inner_cv,
        max_iter=mcfg["kernel_elastic_net"]["max_iter"],
        random_state=seed,
    ).fit(
        train_data["ct"], train_data["rna_log1p"], train_data["y"],
        cell_type_names=train_data["ct_names"],
        gene_names=train_data["gene_names"],
        target_names=train_data["target_names"],
        inner_groups=inner_groups,
    )

    print("Fitting frozen M3_inmf_elastic_net on full Spatial-CITE-seq ...", file=sys.stderr, flush=True)
    models["M3_inmf_elastic_net"] = CellTypeINMFModel(
        n_factors=mcfg["inmf"]["n_factors"],
        n_niches=mcfg["inmf"]["n_niches"],
        lam=mcfg["inmf"]["lam"],
        n_hvg=mcfg["inmf"]["n_hvg"],
        min_spots_expressed=prep["min_spots_expressed"],
        inmf_max_iter=mcfg["inmf"]["max_iter"],
        l1_ratios=mcfg["inmf"]["l1_ratios"],
        n_alphas=mcfg["inmf"]["n_alphas"],
        inner_cv_folds=inner_cv,
        en_max_iter=mcfg["inmf"]["en_max_iter"],
        random_state=seed,
    ).fit(
        train_data["ct"], train_data["rna_log1p"], train_data["y"],
        cell_type_names=train_data["ct_names"],
        gene_names=train_data["gene_names"],
        target_names=train_data["target_names"],
        inner_groups=inner_groups,
    )
    return models


def run_zero_shot_transfer(root: Path, n_bootstrap: int = 2000):
    datasets = yaml.safe_load((root / "configs/datasets.yaml").read_text())
    exp_cfg = yaml.safe_load((root / "configs/experiments.yaml").read_text())
    train_data = load_full_spatial_cite(root, target_transform=exp_cfg["target_transform"])
    models = fit_frozen_aim1_models(train_data, exp_cfg)

    sprox_cfg = datasets["sprox"]
    archive_path = root / "data/raw" / sprox_cfg["archive"]
    target_names = train_data["target_names"]

    transfer_rows = []
    proximity_rows = []
    pred_dir = root / "data/processed/phase4"
    pred_dir.mkdir(parents=True, exist_ok=True)

    for section, sec_cfg in sprox_cfg["sections"].items():
        print(f"\nEvaluating zero-shot transfer on Sprox-seq {section} ({sec_cfg['donor_group']}) ...",
              file=sys.stderr, flush=True)
        spots, ct_sec, rna_raw_log1p = load_sprox_section_inputs(root, section, train_data["ct_names"])
        pla = load_sprox_pla(archive_path, section, sec_cfg, sprox_cfg["pla_probes"], spots)
        blocks = make_visium_spatial_blocks(pla["coords"], n_grid=5)

        rna_aligned_z = align_unsupervised_rna(rna_raw_log1p, train_data["rna_log1p"], nonnegative=False)
        rna_aligned_pos = align_unsupervised_rna(rna_raw_log1p, train_data["rna_log1p"], nonnegative=True)

        # Evaluate both strict frozen-scaler transfer and unsupervised RNA-only alignment
        for scaling_mode in ("train_frozen", "unsupervised_rna_aligned"):
            preds_by_model = {}
            for mname, model in models.items():
                if mname == "B0_cell_type_ols":
                    preds_by_model[mname] = model.predict(ct_sec, feature_names=train_data["ct_names"])
                else:
                    if scaling_mode == "train_frozen":
                        x_rna = rna_raw_log1p
                    elif mname == "M3_inmf_elastic_net":
                        x_rna = rna_aligned_pos
                    else:
                        x_rna = rna_aligned_z
                    preds_by_model[mname] = model.predict(
                        ct_sec, x_rna,
                        cell_type_names=train_data["ct_names"],
                        gene_names=train_data["gene_names"],
                    )

            # Save unsupervised-aligned zero-shot predictions for visualization & auditing
            if scaling_mode == "unsupervised_rna_aligned":
                out_df = pd.DataFrame({
                    "spot_id": spots,
                    "array_row": pla["coords"][:, 0],
                    "array_col": pla["coords"][:, 1],
                })
                for col, target in enumerate(target_names):
                    sprox_p = SPROX_TARGET_NAMES[target]
                    out_df[f"obs_{target}_cp10k"] = pla["protein_log1p_cp10k"][sprox_p].to_numpy()
                    for mname, pmat in preds_by_model.items():
                        out_df[f"pred_{mname}_{target}"] = pmat[:, col]
                out_df.to_csv(pred_dir / f"sprox_{section}_zero_shot_predictions.csv", index=False)

            b0_preds = preds_by_model["B0_cell_type_ols"]
            for col, target in enumerate(target_names):
                sprox_p = SPROX_TARGET_NAMES[target]
                obs = pla["protein_log1p_cp10k"][sprox_p].to_numpy(dtype=float)
                for mname, pmat in preds_by_model.items():
                    base_arg = None if mname == "B0_cell_type_ols" else b0_preds[:, col]
                    ci = block_bootstrap_ci(
                        obs, pmat[:, col], blocks,
                        baseline_predicted=base_arg,
                        n_bootstrap=n_bootstrap,
                        random_seed=42,
                    )
                    transfer_rows.append({
                        "section": section,
                        "donor_group": sec_cfg["donor_group"],
                        "n_spots": len(spots),
                        "scaling_mode": scaling_mode,
                        "model": mname,
                        "target": target,
                        "sprox_protein": sprox_p,
                        **ci,
                    })

            # Canonical ligand-receptor PLA proximity correlations (unsupervised aligned)
            if scaling_mode == "unsupervised_rna_aligned":
                for target, p_a, p_b in CANONICAL_PROXIMITY_PAIRS:
                    col = target_names.index(target)
                    pair_label = f"{p_a}:{p_b}"
                    obs_prox = pla["proximity_log1p_cp10k"][pair_label].to_numpy(dtype=float)
                    nz_pct = float((pla["proximity_raw"][pair_label].to_numpy() > 0).mean() * 100.0)
                    for mname, pmat in preds_by_model.items():
                        base_arg = None if mname == "B0_cell_type_ols" else b0_preds[:, col]
                        ci = block_bootstrap_ci(
                            obs_prox, pmat[:, col], blocks,
                            baseline_predicted=base_arg,
                            n_bootstrap=n_bootstrap,
                            random_seed=42,
                        )
                        proximity_rows.append({
                            "section": section,
                            "donor_group": sec_cfg["donor_group"],
                            "target": target,
                            "proximity_pair": pair_label,
                            "pair_nonzero_pct": round(nz_pct, 1),
                            "model": mname,
                            **ci,
                        })

    return pd.DataFrame(transfer_rows), pd.DataFrame(proximity_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    args = parser.parse_args()
    transfer_df, prox_df = run_zero_shot_transfer(ROOT, n_bootstrap=args.n_bootstrap)
    out_dir = ROOT / "results/tables/03_aim2_sprox_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)
    transfer_df.to_csv(out_dir / "phase4_zero_shot_metrics.csv", index=False)
    prox_df.to_csv(out_dir / "phase4_proximity_metrics.csv", index=False)

    print("\n=== ZERO-SHOT SPROX-SEQ TRANSFER (unsupervised_rna_aligned, Spearman rho) ===")
    sub = transfer_df[transfer_df["scaling_mode"] == "unsupervised_rna_aligned"]
    piv = sub.pivot(index=["section", "model"], columns="target", values="spearman")[
        ["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]
    ].round(4)
    print(piv.to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
