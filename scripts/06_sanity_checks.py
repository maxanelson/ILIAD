#!/usr/bin/env python3
"""Tracked sanity checks and stronger composition controls for ILIAD Aim 1 and Aim 2.

Produces tracked CSV tables under results/tables/04_sanity_checks/ and a run manifest
under run_manifests/:
  1. single_celltype_baselines.csv       - Single deconvolved weights vs B0, B0+RNA PCs, M1
  2. cis_mrna_detection.csv              - Target own-mRNA detection and protein Spearman rho
  3. proximity_pair_share.csv            - Canonical PLA pair share of ligand abundance & ceiling rho
  4. aim1_composition_controls.csv       - Stronger Aim 1 composition baselines & beyond-control M1
  5. aim1_composition_control_deltas.csv - Paired 25-tile spatial block-bootstrap comparisons
  6. aim2_stronger_b0_transfer.csv       - Zero-shot Sprox-seq transfer of B0+RNA PCs vs B0 and M1
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import pandas as pd
import scipy
from scipy import sparse
from scipy.stats import spearmanr
import sklearn
from sklearn.decomposition import PCA
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from iliad.eval import (  # noqa: E402
    _metrics,
    block_bootstrap_ci,
    compute_spatial_inner_groups,
    evaluate_baseline_cv,
    evaluate_multimodal_cv,
)
from iliad.io import member_text, spatial_cite_axes  # noqa: E402
from iliad.models.baseline import CellTypeBaseline  # noqa: E402
from iliad.models.elastic_net import CellTypeElasticNet  # noqa: E402
from iliad.preprocessing import FoldRNAPreprocessor, normalize_rna_log1p_cp10k  # noqa: E402
from iliad.transfer import (  # noqa: E402
    SPROX_TARGET_NAMES,
    align_unsupervised_rna,
    load_sprox_pla,
    make_visium_spatial_blocks,
)

TARGETS = ["PD-L2", "CD86", "VCAM1", "ICAM1", "CD23"]
CIS_GENES = ["VCAM1", "FCER2", "ICAM1", "PDCD1LG2", "CD86"]
CIS_TO_TARGET = {
    "VCAM1": "VCAM1",
    "FCER2": "CD23",
    "ICAM1": "ICAM1",
    "PDCD1LG2": "PD-L2",
    "CD86": "CD86",
}
SINGLE_WEIGHT_TARGETS = ["VCAM1", "CD23", "ICAM1"]
SINGLE_WEIGHT_TYPES = ["FDC", "GCBC", "NBC/MBC"]

# Exact 8 independent non-target lineage ADTs used in deconvolution_benchmark.csv
LINEAGE_ADT_8 = [
    "CD3.CTCATTGTAACTCCT",
    "CD4.TGTTCCCGCTCAACT",
    "IgD.CAGTCTCCGTAGAGT",
    "CD10.CAGCCATTCATTAGG",
    "CD38.TGTACCCGCTTGTGA",
    "CD21.AACCTAGTAGTTCGG",
    "CD324..E.Cadherin..ATCCTTCTCCCTTTC",
    "CD326..Ep.CAM..TTCCGAGCAAGTATC",
]

# Expanded 18 canonical non-target tonsil lineage ADTs (strictly excluding all 5 target ligands)
LINEAGE_ADT_18 = [
    "CD3.CTCATTGTAACTCCT",
    "CD4.TGTTCCCGCTCAACT",
    "CD8.GCGCAACTTGATGAT",
    "CD19.CTGGGCAATTACTCG",
    "CD20.TTCTGGGTCCCTAGA",
    "IgD.CAGTCTCCGTAGAGT",
    "IgM.TAGCGAGCCCGTATA",
    "CD10.CAGCCATTCATTAGG",
    "CD38.TGTACCCGCTTGTGA",
    "CD138..Syndecan.1..GTATAGACCAAAGCC",
    "CD21.AACCTAGTAGTTCGG",
    "CD35.ACTTCCGTCGATCTT",
    "CD14.TCTCAGACCTCCGTA",
    "CD163.GCTTCTCCTTCCTTA",
    "CD11c.TACGCCTATAACTTG",
    "CD56.TCCTTTCCTGATAGG",
    "CD324..E.Cadherin..ATCCTTCTCCCTTTC",
    "CD326..Ep.CAM..TTCCGAGCAAGTATC",
]


def _sha256_short(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:8]


class CellTypePlusRNAPCsBaseline:
    """Deconvolution weights + top-K RNA PCs OLS, with HVG/scaling/PCA fit strictly on training spots."""

    def __init__(
        self,
        *,
        n_pcs: int = 20,
        n_hvg: int = 2000,
        min_spots_expressed: int = 10,
        random_state: int = 42,
    ):
        self.n_pcs = int(n_pcs)
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.random_state = int(random_state)

    def _design_matrix(self, ct: np.ndarray, rna_log1p: np.ndarray, gene_names, *, fit: bool) -> np.ndarray:
        if fit:
            self.prep_ = FoldRNAPreprocessor(
                n_hvg=self.n_hvg,
                min_spots_expressed=self.min_spots_expressed,
                standardize=True,
            )
            x_rna = self.prep_.fit_transform(rna_log1p, gene_names)
            k = min(self.n_pcs, x_rna.shape[0] - 1, x_rna.shape[1])
            self.pca_ = PCA(n_components=k, random_state=self.random_state)
            z = self.pca_.fit_transform(x_rna)
            self.pc_names_ = [f"rna_pc_{i + 1}" for i in range(k)]
        else:
            x_rna = self.prep_.transform(rna_log1p, gene_names)
            z = self.pca_.transform(x_rna)
        return np.hstack([ct, z])

    def fit(
        self,
        cell_types: np.ndarray,
        rna_log1p: np.ndarray,
        targets: np.ndarray,
        *,
        cell_type_names,
        gene_names,
        target_names,
        inner_groups=None,
    ):
        ct = np.asarray(cell_types, dtype=float)
        y = np.asarray(targets, dtype=float)
        self.cell_type_names_ = list(cell_type_names)
        self.target_names_ = list(target_names)
        design = self._design_matrix(ct, rna_log1p, gene_names, fit=True)
        self.feature_names_ = self.cell_type_names_ + self.pc_names_
        self.ols_ = CellTypeBaseline().fit(
            design, y, feature_names=self.feature_names_, target_names=self.target_names_
        )
        return self

    def predict(self, cell_types: np.ndarray, rna_log1p: np.ndarray, *, cell_type_names, gene_names) -> np.ndarray:
        ct = np.asarray(cell_types, dtype=float)
        design = self._design_matrix(ct, rna_log1p, gene_names, fit=False)
        return self.ols_.predict(design, feature_names=self.feature_names_)


class ElasticNetBeyondRNAPCs:
    """Two-stage control: unpenalized B0 + top-K RNA PCs, then Elastic Net on 2,000 HVGs predicting residuals."""

    def __init__(
        self,
        *,
        n_pcs: int = 20,
        n_hvg: int = 2000,
        min_spots_expressed: int = 10,
        l1_ratios=(0.1, 0.5, 0.9),
        n_alphas: int = 20,
        inner_cv_folds: int = 4,
        max_iter: int = 4000,
        random_state: int = 42,
    ):
        self.n_pcs = int(n_pcs)
        self.n_hvg = int(n_hvg)
        self.min_spots_expressed = int(min_spots_expressed)
        self.l1_ratios = tuple(l1_ratios)
        self.n_alphas = int(n_alphas)
        self.inner_cv_folds = int(inner_cv_folds)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)

    def fit(
        self,
        cell_types: np.ndarray,
        rna_log1p: np.ndarray,
        targets: np.ndarray,
        *,
        cell_type_names,
        gene_names,
        target_names,
        inner_groups=None,
    ):
        self.pc_prep_ = FoldRNAPreprocessor(
            n_hvg=self.n_hvg,
            min_spots_expressed=self.min_spots_expressed,
            standardize=True,
        )
        x_rna = self.pc_prep_.fit_transform(rna_log1p, gene_names)
        k = min(self.n_pcs, x_rna.shape[0] - 1, x_rna.shape[1])
        self.pca_ = PCA(n_components=k, random_state=self.random_state)
        z_train = self.pca_.fit_transform(x_rna)
        self.ext_names_ = list(cell_type_names) + [f"rna_pc_{i + 1}" for i in range(k)]
        ext_train = np.hstack([np.asarray(cell_types, dtype=float), z_train])

        self.en_ = CellTypeElasticNet(
            n_hvg=self.n_hvg,
            min_spots_expressed=self.min_spots_expressed,
            l1_ratios=self.l1_ratios,
            n_alphas=self.n_alphas,
            inner_cv_folds=self.inner_cv_folds,
            max_iter=self.max_iter,
            random_state=self.random_state,
        ).fit(
            ext_train,
            rna_log1p,
            targets,
            cell_type_names=self.ext_names_,
            gene_names=gene_names,
            target_names=target_names,
            inner_groups=inner_groups,
        )
        return self

    def predict(self, cell_types: np.ndarray, rna_log1p: np.ndarray, *, cell_type_names, gene_names) -> np.ndarray:
        x_rna = self.pc_prep_.transform(rna_log1p, gene_names)
        z_val = self.pca_.transform(x_rna)
        ext_val = np.hstack([np.asarray(cell_types, dtype=float), z_val])
        return self.en_.predict(
            ext_val, rna_log1p, cell_type_names=self.ext_names_, gene_names=gene_names
        )


def load_spatial_cite_adts(root: Path, datasets_cfg: dict, spot_ids: list[str], protein_umis: np.ndarray):
    """Load full Spatial-CITE-seq ADT matrix aligned to spot_ids on exact log1p_cp10k scale."""
    cite_cfg = datasets_cfg["spatial_cite"]
    archive_path = root / "data/raw" / cite_cfg["archive"]
    with tarfile.open(archive_path, "r:*") as arc:
        _, p_panel = spatial_cite_axes(arc, cite_cfg["protein_sample"])
        raw_rows = {}
        with member_text(arc, f"{cite_cfg['protein_sample']}_*.tsv*") as stream:
            next(stream)
            for line in stream:
                spot, rest = line.rstrip("\r\n").split("\t", 1)
                raw_rows[spot.strip('"')] = np.fromstring(rest, sep="\t")
    mat = np.vstack([raw_rows[s] for s in spot_ids])
    # Verify denominator matches spot_qc.csv protein_umis
    if not np.allclose(mat.sum(axis=1), protein_umis):
        raise ValueError("Loaded ADT total UMIs do not match spot_qc.csv protein_umis")
    log1p_cp10k = np.log1p(mat / protein_umis[:, None] * 1e4)
    return pd.DataFrame(log1p_cp10k, index=spot_ids, columns=p_panel)


def summarize_oof(model_name: str, y: np.ndarray, preds: np.ndarray, fold_by_spot: np.ndarray, blocks: np.ndarray,
                  b0_preds: np.ndarray, target_names: list[str], n_bootstrap: int, seed: int) -> list[dict]:
    rows = []
    unique_folds = sorted(np.unique(fold_by_spot).tolist())
    for col, target in enumerate(target_names):
        fold_r2s = []
        fold_rs = []
        for f in unique_folds:
            mask = fold_by_spot == f
            fm = _metrics(y[mask, col], preds[mask, col])
            fold_r2s.append(fm["r2"])
            fold_rs.append(fm["pearson"])
        base_arg = None if model_name == "B0_cell_type_ols" else b0_preds[:, col]
        ci = block_bootstrap_ci(
            y[:, col],
            preds[:, col],
            blocks,
            baseline_predicted=base_arg,
            n_bootstrap=n_bootstrap,
            random_seed=seed,
        )
        rows.append({
            "split": "primary_2d_500um",
            "model": model_name,
            "target": target,
            "fold_mean_r2": float(np.mean(fold_r2s)),
            "fold_sd_r2": float(np.std(fold_r2s, ddof=1)),
            "fold_mean_pearson": float(np.mean(fold_rs)),
            **ci,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/tables/04_sanity_checks")
    args = parser.parse_args()

    t0 = time.time()
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tracked_inputs = []
    seen_inputs = set()

    def track(rel_path: str) -> Path:
        p = ROOT / rel_path
        if rel_path not in seen_inputs:
            tracked_inputs.append({"path": rel_path, "sha256_short": _sha256_short(p)})
            seen_inputs.add(rel_path)
        return p

    datasets_cfg = yaml.safe_load(track("configs/datasets.yaml").read_text())
    exp_cfg = yaml.safe_load(track("configs/experiments.yaml").read_text())
    seed = int(args.seed)
    n_boot = int(args.n_bootstrap)

    # =========================================================================
    # Load Spatial-CITE-seq bundle on primary_2d_500um split
    # =========================================================================
    split = json.loads(track("data/processed/splits/spatial_cv.json").read_text())
    folds = split["folds"]
    sp_df = pd.DataFrame(split["spots"])
    spot_ids = sp_df["spot_id"].tolist()
    coords = sp_df[["x_um", "y_um"]].to_numpy(dtype=float)
    blocks_sc = ((sp_df["x_um"] // 500).astype(int) * 10 + (sp_df["y_um"] // 500).astype(int)).to_numpy()
    inner_blk = float(min(300.0, split["block_size_um"]))

    mix_df = pd.read_csv(track("data/processed/deconvolution/spatial_cite_mixtures.csv")).set_index("spot_id")
    ct_names = list(mix_df.columns)
    ct = mix_df.loc[spot_ids, ct_names].to_numpy(dtype=float)

    qc_df = pd.read_csv(track("data/processed/spatial_cite/spot_qc.csv")).set_index("spot_id").loc[spot_ids]
    raw_y = qc_df[TARGETS].to_numpy(dtype=float)
    protein_umis = qc_df["protein_umis"].to_numpy(dtype=float)
    y = np.log1p(raw_y / protein_umis[:, None] * 1e4)

    rna_spots = track("data/processed/rna/spatial_cite_spots.txt").read_text().splitlines()
    rna_idx = {s: i for i, s in enumerate(rna_spots)}
    rna_order = [rna_idx[s] for s in spot_ids]
    rna_counts = sparse.load_npz(track("data/processed/rna/spatial_cite_counts.npz")).tocsr()[rna_order]
    gene_names = pd.read_csv(track("data/processed/rna/gene_mapping.csv"), dtype=str, keep_default_na=False)[
        "gene"
    ].tolist()
    rna_log1p = normalize_rna_log1p_cp10k(rna_counts)

    # Load saved Phase 3 M1 OOF and B0 OOF for exact consistency check
    b0_oof_df = pd.read_csv(track("data/processed/baseline/oof_predictions.csv"))
    m1_oof_df = pd.read_csv(track("data/processed/phase3/M1_elastic_net_oof_predictions.csv"))
    b0_saved = b0_oof_df.pivot(index="spot_id", columns="target", values="predicted").loc[spot_ids, TARGETS].to_numpy()
    m1_saved = m1_oof_df.pivot(index="spot_id", columns="target", values="predicted").loc[spot_ids, TARGETS].to_numpy()
    fold_by_spot = (
        m1_oof_df.drop_duplicates("spot_id").set_index("spot_id").loc[spot_ids, "fold"].to_numpy(dtype=int)
    )

    # Load non-target lineage ADTs from raw archive (zero target leakage)
    print("Loading Spatial-CITE-seq non-target lineage ADTs ...", file=sys.stderr, flush=True)
    track(f"data/raw/{datasets_cfg['spatial_cite']['archive']}")
    adt_df = load_spatial_cite_adts(ROOT, datasets_cfg, spot_ids, protein_umis)
    adt_8 = adt_df[LINEAGE_ADT_8].to_numpy(dtype=float)
    adt_7_nocd21_cols = [c for c in LINEAGE_ADT_8 if not c.startswith("CD21.")]
    adt_7_nocd21 = adt_df[adt_7_nocd21_cols].to_numpy(dtype=float)
    adt_18 = adt_df[LINEAGE_ADT_18].to_numpy(dtype=float)

    # =========================================================================
    # Part 1: Aim 1 Stronger Composition Controls (primary_2d_500um)
    # =========================================================================
    prep = exp_cfg["preprocessing"]
    mcfg = exp_cfg["models"]["elastic_net"]
    inner_cv = int(exp_cfg["inner_cv_folds"])
    exp_seed = int(exp_cfg["random_seed"])

    preds_aim1 = {
        "B0_cell_type_ols": b0_saved,
        "M1_elastic_net": m1_saved,
    }

    print("Running B0_plus_rna_pc10 CV ...", file=sys.stderr, flush=True)
    _, preds_aim1["B0_plus_rna_pc10"], _, _ = evaluate_multimodal_cv(
        lambda: CellTypePlusRNAPCsBaseline(
            n_pcs=10, n_hvg=prep["n_hvg"], min_spots_expressed=prep["min_spots_expressed"], random_state=exp_seed
        ),
        spot_ids, ct, ct_names, rna_log1p, gene_names, y, TARGETS, folds,
        coordinates_um=coords, inner_block_size_um=inner_blk, raw_targets=raw_y,
    )

    print("Running B0_plus_rna_pc20 CV ...", file=sys.stderr, flush=True)
    _, preds_aim1["B0_plus_rna_pc20"], _, _ = evaluate_multimodal_cv(
        lambda: CellTypePlusRNAPCsBaseline(
            n_pcs=20, n_hvg=prep["n_hvg"], min_spots_expressed=prep["min_spots_expressed"], random_state=exp_seed
        ),
        spot_ids, ct, ct_names, rna_log1p, gene_names, y, TARGETS, folds,
        coordinates_um=coords, inner_block_size_um=inner_blk, raw_targets=raw_y,
    )

    print("Running M1_beyond_rna_pc20 CV ...", file=sys.stderr, flush=True)
    _, preds_aim1["M1_beyond_rna_pc20"], _, _ = evaluate_multimodal_cv(
        lambda: ElasticNetBeyondRNAPCs(
            n_pcs=20,
            n_hvg=prep["n_hvg"],
            min_spots_expressed=prep["min_spots_expressed"],
            l1_ratios=mcfg["l1_ratios"],
            n_alphas=mcfg["n_alphas"],
            inner_cv_folds=inner_cv,
            max_iter=mcfg["max_iter"],
            random_state=exp_seed,
        ),
        spot_ids, ct, ct_names, rna_log1p, gene_names, y, TARGETS, folds,
        coordinates_um=coords, inner_block_size_um=inner_blk, raw_targets=raw_y,
    )

    print("Running oracle lineage-ADT baselines (8-panel, 7-panel no CD21, 18-panel) ...", file=sys.stderr, flush=True)
    _, preds_aim1["B0_lineage_adt_8"], _ = evaluate_baseline_cv(
        spot_ids, adt_8, LINEAGE_ADT_8, y, TARGETS, folds, raw_targets=raw_y
    )
    _, preds_aim1["B0_lineage_adt_7_no_cd21"], _ = evaluate_baseline_cv(
        spot_ids, adt_7_nocd21, adt_7_nocd21_cols, y, TARGETS, folds, raw_targets=raw_y
    )
    _, preds_aim1["B0_lineage_adt_18"], _ = evaluate_baseline_cv(
        spot_ids, adt_18, LINEAGE_ADT_18, y, TARGETS, folds, raw_targets=raw_y
    )

    print("Running M1_beyond_lineage_adt_8 CV ...", file=sys.stderr, flush=True)
    _, preds_aim1["M1_beyond_lineage_adt_8"], _, _ = evaluate_multimodal_cv(
        lambda: CellTypeElasticNet(
            n_hvg=prep["n_hvg"],
            min_spots_expressed=prep["min_spots_expressed"],
            l1_ratios=mcfg["l1_ratios"],
            n_alphas=mcfg["n_alphas"],
            inner_cv_folds=inner_cv,
            max_iter=mcfg["max_iter"],
            random_state=exp_seed,
        ),
        spot_ids, adt_8, LINEAGE_ADT_8, rna_log1p, gene_names, y, TARGETS, folds,
        coordinates_um=coords, inner_block_size_um=inner_blk, raw_targets=raw_y,
    )

    print("Running M1_beyond_lineage_adt_18 CV ...", file=sys.stderr, flush=True)
    _, preds_aim1["M1_beyond_lineage_adt_18"], _, _ = evaluate_multimodal_cv(
        lambda: CellTypeElasticNet(
            n_hvg=prep["n_hvg"],
            min_spots_expressed=prep["min_spots_expressed"],
            l1_ratios=mcfg["l1_ratios"],
            n_alphas=mcfg["n_alphas"],
            inner_cv_folds=inner_cv,
            max_iter=mcfg["max_iter"],
            random_state=exp_seed,
        ),
        spot_ids, adt_18, LINEAGE_ADT_18, rna_log1p, gene_names, y, TARGETS, folds,
        coordinates_um=coords, inner_block_size_um=inner_blk, raw_targets=raw_y,
    )

    control_rows = []
    for mname, pmat in preds_aim1.items():
        control_rows.extend(
            summarize_oof(mname, y, pmat, fold_by_spot, blocks_sc, b0_saved, TARGETS, n_boot, seed)
        )
    controls_df = pd.DataFrame(control_rows)
    controls_df.to_csv(out_dir / "aim1_composition_controls.csv", index=False)

    # Paired bootstrap deltas for key composition-control questions
    pair_specs = [
        ("M1_elastic_net", "B0_plus_rna_pc10"),
        ("M1_elastic_net", "B0_plus_rna_pc20"),
        ("M1_beyond_rna_pc20", "B0_plus_rna_pc20"),
        ("M1_beyond_lineage_adt_8", "B0_lineage_adt_8"),
        ("M1_beyond_lineage_adt_18", "B0_lineage_adt_18"),
        ("B0_plus_rna_pc20", "B0_cell_type_ols"),
        ("B0_lineage_adt_8", "B0_cell_type_ols"),
        ("B0_lineage_adt_18", "B0_cell_type_ols"),
    ]
    delta_rows = []
    for cand, base in pair_specs:
        for col, target in enumerate(TARGETS):
            ci = block_bootstrap_ci(
                y[:, col],
                preds_aim1[cand][:, col],
                blocks_sc,
                baseline_predicted=preds_aim1[base][:, col],
                n_bootstrap=n_boot,
                random_seed=seed,
            )
            delta_rows.append({
                "split": "primary_2d_500um",
                "model": cand,
                "baseline": base,
                "target": target,
                **ci,
            })
    deltas_df = pd.DataFrame(delta_rows)
    deltas_df.to_csv(out_dir / "aim1_composition_control_deltas.csv", index=False)

    # =========================================================================
    # Part 2: Aim 2 Zero-Shot Transfer of Stronger B0 (B0 + RNA PCs) & Single Weights
    # =========================================================================
    print("Fitting frozen B0_plus_rna_pc10 and B0_plus_rna_pc20 on full Spatial-CITE-seq ...",
          file=sys.stderr, flush=True)
    frozen_pc10 = CellTypePlusRNAPCsBaseline(
        n_pcs=10, n_hvg=prep["n_hvg"], min_spots_expressed=prep["min_spots_expressed"], random_state=exp_seed
    ).fit(ct, rna_log1p, y, cell_type_names=ct_names, gene_names=gene_names, target_names=TARGETS)
    frozen_pc20 = CellTypePlusRNAPCsBaseline(
        n_pcs=20, n_hvg=prep["n_hvg"], min_spots_expressed=prep["min_spots_expressed"], random_state=exp_seed
    ).fit(ct, rna_log1p, y, cell_type_names=ct_names, gene_names=gene_names, target_names=TARGETS)

    single_rows = []
    # Spatial-CITE-seq rows for single-weight comparison
    for t in SINGLE_WEIGHT_TARGETS:
        col = TARGETS.index(t)
        obs_t = y[:, col]
        for label, pred_vec in [
            ("B0", preds_aim1["B0_cell_type_ols"][:, col]),
            ("B0_plus_rna_pc20", preds_aim1["B0_plus_rna_pc20"][:, col]),
            ("M1", preds_aim1["M1_elastic_net"][:, col]),
        ]:
            ci = block_bootstrap_ci(obs_t, pred_vec, blocks_sc, n_bootstrap=n_boot, random_seed=seed)
            single_rows.append(("spatial_cite", t, label, ci["spearman"], ci["spearman_ci_low"], ci["spearman_ci_high"]))
        for ct_name in SINGLE_WEIGHT_TYPES:
            ci = block_bootstrap_ci(
                obs_t, mix_df.loc[spot_ids, ct_name].to_numpy(dtype=float), blocks_sc,
                n_bootstrap=n_boot, random_seed=seed,
            )
            single_rows.append(("spatial_cite", t, ct_name, ci["spearman"], ci["spearman_ci_low"], ci["spearman_ci_high"]))

    aim2_ctrl_rows = []
    sprox_cfg = datasets_cfg["sprox"]
    sprox_archive = track(f"data/raw/{sprox_cfg['archive']}")
    for s in ["A1", "B1", "D1"]:
        p_df = pd.read_csv(track(f"data/processed/phase4/sprox_{s}_zero_shot_predictions.csv")).set_index("spot_id")
        s_spots = track(f"data/processed/rna/sprox_{s}_spots.txt").read_text().splitlines()
        m_df = pd.read_csv(track(f"data/processed/deconvolution/sprox_{s}_mixtures.csv")).set_index("spot_id")
        counts_s = sparse.load_npz(track(f"data/processed/rna/sprox_{s}_counts.npz")).tocsr()
        s_idx = {sp: i for i, sp in enumerate(s_spots)}
        order_s = [s_idx[sp] for sp in p_df.index]
        rna_s_log1p = normalize_rna_log1p_cp10k(counts_s[order_s])
        rna_s_aligned = align_unsupervised_rna(rna_s_log1p, rna_log1p, nonnegative=False)
        ct_s = m_df.loc[p_df.index, ct_names].to_numpy(dtype=float)
        blocks_s = make_visium_spatial_blocks(p_df[["array_row", "array_col"]].to_numpy(), n_grid=5)

        pred_pc10 = frozen_pc10.predict(ct_s, rna_s_aligned, cell_type_names=ct_names, gene_names=gene_names)
        pred_pc20 = frozen_pc20.predict(ct_s, rna_s_aligned, cell_type_names=ct_names, gene_names=gene_names)

        for col, t in enumerate(TARGETS):
            obs_s = p_df[f"obs_{t}_cp10k"].to_numpy(dtype=float)
            b0_s = p_df[f"pred_B0_cell_type_ols_{t}"].to_numpy(dtype=float)
            m1_s = p_df[f"pred_M1_elastic_net_{t}"].to_numpy(dtype=float)

            for mname, pvec, base_vec, base_name in [
                ("B0_plus_rna_pc10", pred_pc10[:, col], b0_s, "B0_cell_type_ols"),
                ("B0_plus_rna_pc20", pred_pc20[:, col], b0_s, "B0_cell_type_ols"),
                ("M1_elastic_net", m1_s, pred_pc20[:, col], "B0_plus_rna_pc20"),
            ]:
                ci = block_bootstrap_ci(
                    obs_s, pvec, blocks_s, baseline_predicted=base_vec, n_bootstrap=n_boot, random_seed=seed
                )
                aim2_ctrl_rows.append({
                    "section": s,
                    "donor_group": sprox_cfg["sections"][s]["donor_group"],
                    "target": t,
                    "model": mname,
                    "baseline": base_name,
                    **ci,
                })

            if t in SINGLE_WEIGHT_TARGETS:
                for label, vec in [("B0", b0_s), ("B0_plus_rna_pc20", pred_pc20[:, col]), ("M1", m1_s)]:
                    ci = block_bootstrap_ci(obs_s, vec, blocks_s, n_bootstrap=n_boot, random_seed=seed)
                    single_rows.append((s, t, label, ci["spearman"], ci["spearman_ci_low"], ci["spearman_ci_high"]))
                for ct_name in SINGLE_WEIGHT_TYPES:
                    ci = block_bootstrap_ci(
                        obs_s, m_df.loc[p_df.index, ct_name].to_numpy(dtype=float), blocks_s,
                        n_bootstrap=n_boot, random_seed=seed,
                    )
                    single_rows.append((s, t, ct_name, ci["spearman"], ci["spearman_ci_low"], ci["spearman_ci_high"]))

    single_df = pd.DataFrame(single_rows, columns=["dataset", "target", "predictor", "spearman", "ci_low", "ci_high"])
    single_df.to_csv(out_dir / "single_celltype_baselines.csv", index=False)
    aim2_ctrl_df = pd.DataFrame(aim2_ctrl_rows)
    aim2_ctrl_df.to_csv(out_dir / "aim2_stronger_b0_transfer.csv", index=False)

    # =========================================================================
    # Part 3: Cis own-mRNA detection & own-protein correlation
    # =========================================================================
    gidx = {g: i for i, g in enumerate(gene_names)}
    det_rows = []
    for ds in ["spatial_cite", "sprox_A1", "sprox_B1", "sprox_D1"]:
        X = sparse.load_npz(track(f"data/processed/rna/{ds}_counts.npz")).tocsr()
        tot = np.asarray(X.sum(axis=1)).ravel()
        ds_spots = track(f"data/processed/rna/{ds}_spots.txt").read_text().splitlines()
        if ds == "spatial_cite":
            q = pd.read_csv(ROOT / "data/processed/spatial_cite/spot_qc.csv").set_index("spot_id").loc[ds_spots]
            prot = {t: np.log1p(q[t] / q["protein_umis"] * 1e4).to_numpy() for t in CIS_TO_TARGET.values()}
        else:
            p = pd.read_csv(ROOT / f"data/processed/phase4/{ds}_zero_shot_predictions.csv").set_index("spot_id")
            keep = [i for i, sp in enumerate(ds_spots) if sp in p.index]
            X, tot, ds_spots = X[keep], tot[keep], [ds_spots[i] for i in keep]
            prot = {t: p.loc[ds_spots, f"obs_{t}_cp10k"].to_numpy() for t in CIS_TO_TARGET.values()}
        for g in CIS_GENES:
            col_raw = X[:, gidx[g]].toarray().ravel()
            mrna = np.log1p(col_raw / tot * 1e4)
            rho = float(spearmanr(mrna, prot[CIS_TO_TARGET[g]]).statistic)
            det_rows.append({
                "dataset": ds,
                "gene": g,
                "target": CIS_TO_TARGET[g],
                "pct_spots_detected": round(100.0 * float((col_raw > 0).mean()), 1),
                "mean_umis": round(float(col_raw.mean()), 3),
                "median_total_umis": float(np.median(tot)),
                "cis_mrna_vs_own_protein_spearman": round(rho, 3),
            })
    det_df = pd.DataFrame(det_rows)
    det_df.to_csv(out_dir / "cis_mrna_detection.csv", index=False)

    # =========================================================================
    # Part 4: Sprox-seq canonical proximity pair share & measured-abundance ceiling
    # =========================================================================
    prox_rows = []
    for s in ["A1", "B1", "D1"]:
        s_spots = (ROOT / f"data/processed/rna/sprox_{s}_spots.txt").read_text().splitlines()
        pla = load_sprox_pla(sprox_archive, s, sprox_cfg["sections"][s], sprox_cfg["pla_probes"], s_spots)
        for prot_name, pair_name in [
            ("VCAM1", "VCAM1:ITGA4"),
            ("CD23", "CD23:CD21"),
            ("PDL2", "PDL2:CD279"),
            ("CD86", "CD86:CD28"),
            ("ICAM1", "ICAM1:LFA1"),
        ]:
            a_raw = pla["protein_raw"][prot_name].to_numpy()
            p_raw = pla["proximity_raw"][pair_name].to_numpy()
            rho = float(
                spearmanr(
                    pla["protein_log1p_cp10k"][prot_name],
                    pla["proximity_log1p_cp10k"][pair_name],
                ).statistic
            )
            prox_rows.append({
                "section": s,
                "protein": prot_name,
                "pair": pair_name,
                "pair_share_of_abundance_pct": round(100.0 * float(p_raw.sum() / a_raw.sum()), 2),
                "observed_abundance_vs_pair_spearman": round(rho, 3),
            })
    prox_df = pd.DataFrame(prox_rows)
    prox_df.to_csv(out_dir / "proximity_pair_share.csv", index=False)

    # =========================================================================
    # Write tracked run manifest
    # =========================================================================
    finished = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    run_id = f"{finished[:10]}_{finished[11:19].replace(':', '-')}_sanity_checks"
    output_files = [
        "single_celltype_baselines.csv",
        "cis_mrna_detection.csv",
        "proximity_pair_share.csv",
        "aim1_composition_controls.csv",
        "aim1_composition_control_deltas.csv",
        "aim2_stronger_b0_transfer.csv",
    ]
    manifest = {
        "run_id": run_id,
        "script": "scripts/06_sanity_checks.py",
        "started_at": started,
        "finished_at": finished,
        "duration_seconds": round(time.time() - t0, 2),
        "python_version": sys.version.split()[0],
        "package_versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
        },
        "seed": seed,
        "inputs": tracked_inputs,
        "parameters": {
            "n_bootstrap": n_boot,
            "bootstrap_units": "Spatial-CITE 25 primary 500um tiles; Sprox-seq 5x5 array-coordinate grid",
            "aim1_split": "primary_2d_500um",
            "target_transform": "log1p_cp10k",
            "lineage_adt_8": LINEAGE_ADT_8,
            "lineage_adt_18": LINEAGE_ADT_18,
            "rna_pc_controls": [10, 20],
        },
        "outputs": [
            {
                "path": str((out_dir / fname).relative_to(ROOT)),
                "rows": int(len(pd.read_csv(out_dir / fname))),
            }
            for fname in output_files
        ],
    }
    manifest_dir = ROOT / "run_manifests"
    manifest_dir.mkdir(exist_ok=True)
    manifest_path = manifest_dir / f"{run_id}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    # Summary printouts
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    print("\n=== AIM 1 STRONGER COMPOSITION CONTROLS (VCAM1, CD23, ICAM1) ===")
    sub_c = controls_df[controls_df["target"].isin(["VCAM1", "CD23", "ICAM1"])][
        ["target", "model", "r2", "fold_mean_r2", "pearson", "spearman", "delta_r2", "delta_r2_p_gt0", "delta_pearson", "delta_pearson_p_gt0"]
    ].copy()
    print(sub_c.round(4).to_string(index=False))

    print("\n=== AIM 1 PAIRED CONTROL DELTAS (VCAM1, CD23, ICAM1) ===")
    sub_d = deltas_df[deltas_df["target"].isin(["VCAM1", "CD23", "ICAM1"])][
        ["target", "model", "baseline", "delta_r2", "delta_r2_ci_low", "delta_r2_ci_high", "delta_r2_p_gt0",
         "delta_pearson", "delta_pearson_ci_low", "delta_pearson_ci_high", "delta_pearson_p_gt0"]
    ].copy()
    print(sub_d.round(4).to_string(index=False))

    print("\n=== AIM 2 STRONGER B0 TRANSFER (VCAM1, CD23, ICAM1) ===")
    sub_a2 = aim2_ctrl_df[aim2_ctrl_df["target"].isin(["VCAM1", "CD23", "ICAM1"])][
        ["section", "target", "model", "baseline", "spearman", "delta_spearman", "delta_spearman_ci_low", "delta_spearman_ci_high", "delta_spearman_p_gt0"]
    ].copy()
    print(sub_a2.round(4).to_string(index=False))
    print(f"\n[manifest] {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
