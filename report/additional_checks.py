"""Checks added for the third version of the report. Run from the repository root.

1. spatial_scale.csv: share of protein variance between 500 um tiles, and spatial
   autocorrelation at the buffer distances.
2. fixed_scale_controls.csv: transfer of the 20-PC control with training RNA scales
   (the pipeline only saved the RNA-aligned version) and of single mixture weights,
   each with the paired block-bootstrap difference from M1 at the same fixed scales.
"""
import hashlib
import json
import platform
import runpy
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
import yaml
from scipy.spatial.distance import cdist

from iliad.eval import block_bootstrap_ci, compute_spatial_inner_groups
from iliad.transfer import SPROX_TARGET_NAMES, align_unsupervised_rna, load_sprox_pla, make_visium_spatial_blocks

ROOT, HERE = Path.cwd(), Path(__file__).resolve().parent
SEED, N_BOOT = 42, 2000
started, t0 = datetime.now(timezone.utc).astimezone(), time.time()

s05 = runpy.run_path(str(ROOT / "scripts/05_zero_shot_transfer.py"))
s06 = runpy.run_path(str(ROOT / "scripts/06_sanity_checks.py"))
train = s05["load_full_spatial_cite"](ROOT)
targets, names, genes = train["target_names"], train["ct_names"], train["gene_names"]
exp = yaml.safe_load((ROOT / "configs/experiments.yaml").read_text())
cfg = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())["sprox"]

# 1. Spatial scale of the measured proteins
blocks = compute_spatial_inner_groups(train["coords"], block_size_um=500)
distance = cdist(train["coords"], train["coords"])
rows = []
for j, t in enumerate(targets):
    y = pd.Series(train["y"][:, j])
    between = ((y.groupby(blocks).transform("mean") - y.mean()) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    z = ((y - y.mean()) / y.std(ddof=0)).to_numpy()
    product = np.outer(z, z)
    rows.append(dict(target=t, between_tile_share=between, within_tile_share=1 - between,
                     **{f"autocorrelation_{d}um": product[np.abs(distance - d) < 1].mean() for d in (50, 150, 250, 500)}))
pd.DataFrame(rows).to_csv(HERE / "checks/spatial_scale.csv", index=False)
del distance, product

# 2. Fixed-scale transfer of the 20-PC control
prep = exp["preprocessing"]
pc20 = s06["CellTypePlusRNAPCsBaseline"](
    n_pcs=20, n_hvg=prep["n_hvg"], min_spots_expressed=prep["min_spots_expressed"], random_state=SEED
).fit(train["ct"], train["rna_log1p"], train["y"], cell_type_names=names, gene_names=genes, target_names=targets)
m1 = s05["fit_frozen_aim1_models"](train, exp)["M1_elastic_net"]
saved_m1 = pd.read_csv(ROOT / "results/tables/03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv")
saved_m1 = saved_m1[(saved_m1.scaling_mode == "train_frozen") & (saved_m1.model == "M1_elastic_net")].set_index(["section", "target"])
saved_pc = pd.read_csv(ROOT / "results/tables/04_sanity_checks/aim2_stronger_b0_transfer.csv")
saved_pc = saved_pc[saved_pc.model == "B0_plus_rna_pc20"].set_index(["section", "target"])
rows = []
for section, params in cfg["sections"].items():
    spots, weights, rna = s05["load_sprox_section_inputs"](ROOT, section, names)
    pla = load_sprox_pla(ROOT / "data/raw" / cfg["archive"], section, params, cfg["pla_probes"], spots)
    grid = make_visium_spatial_blocks(pla["coords"], n_grid=5)
    kw = dict(cell_type_names=names, gene_names=genes)
    reference, fixed = m1.predict(weights, rna, **kw), pc20.predict(weights, rna, **kw)
    aligned = pc20.predict(weights, align_unsupervised_rna(rna, train["rna_log1p"]), **kw)
    for j, t in enumerate(targets):
        obs = pla["protein_log1p_cp10k"][SPROX_TARGET_NAMES[t]].to_numpy()
        candidates = {"B0_plus_rna_pc20": fixed[:, j]}
        candidates |= {f"weight:{k}": weights[:, names.index(k)] for k in ("GCBC", "NBC/MBC", "FDC")}
        # The refit and the aligned control must reproduce the archived correlations.
        np.testing.assert_allclose(block_bootstrap_ci(obs, aligned[:, j], grid, n_bootstrap=2)["spearman"],
                                   saved_pc.at[(section, t), "spearman"], atol=1e-6)
        for label, values in candidates.items():
            ci = block_bootstrap_ci(obs, reference[:, j], grid, baseline_predicted=values,
                                    n_bootstrap=N_BOOT, random_seed=SEED)
            np.testing.assert_allclose(ci["spearman"], saved_m1.at[(section, t), "spearman"], atol=1e-6)
            rows.append(dict(section=section, target=t, comparator=label,
                             spearman=ci["spearman"] - ci["delta_spearman"], m1_spearman=ci["spearman"],
                             m1_minus=ci["delta_spearman"], low=ci["delta_spearman_ci_low"],
                             high=ci["delta_spearman_ci_high"], n_spots=len(spots)))
    del rna, aligned
result = pd.DataFrame(rows)
result.to_csv(HERE / "checks/fixed_scale_controls.csv", index=False)

def digest(path):
    return dict(path=str(path.relative_to(ROOT)), sha256_short=hashlib.sha256(path.read_bytes()).hexdigest()[:8])

finished = datetime.now(timezone.utc).astimezone()
run_id = f"{finished:%Y-%m-%d_%H-%M-%S}_additional_checks"
inputs = [ROOT / "configs/experiments.yaml", ROOT / "configs/datasets.yaml", ROOT / "data/raw" / cfg["archive"],
          ROOT / "data/processed/spatial_cite/spot_qc.csv", ROOT / "data/processed/rna/spatial_cite_counts.npz",
          ROOT / "data/processed/deconvolution/spatial_cite_mixtures.csv"]
inputs += [ROOT / f"data/processed/rna/sprox_{s}_counts.npz" for s in cfg["sections"]]
inputs += [ROOT / f"data/processed/deconvolution/sprox_{s}_mixtures.csv" for s in cfg["sections"]]
(HERE / "run_manifests").mkdir(exist_ok=True)
(HERE / f"run_manifests/{run_id}.json").write_text(json.dumps(dict(
    run_id=run_id, script=Path(__file__).name, started_at=started.isoformat(timespec="seconds"),
    finished_at=finished.isoformat(timespec="seconds"), duration_seconds=round(time.time() - t0, 1),
    python_version=platform.python_version(),
    package_versions=dict(numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                          **{"scikit-learn": sklearn.__version__}),
    seed=SEED, inputs=[digest(p) for p in inputs],
    cohort_counts=dict(training_pixels=len(train["y"]), **result.groupby("section").n_spots.first().astype(int).to_dict()),
    parameters=dict(n_bootstrap=N_BOOT, n_pcs=20, tile_um=500, section_grid="5x5", rna_scale="training (fixed)"),
    outputs=["checks/spatial_scale.csv", "checks/fixed_scale_controls.csv"],
    headline_result="; ".join(f"{r.section} VCAM1 PC20 fixed rho {r.spearman:.3f}, M1 minus PC20 {r.m1_minus:+.3f}"
                              for r in result[(result.target == "VCAM1") & (result.comparator == "B0_plus_rna_pc20")].itertuples()),
    notes="Single-weight comparisons are post hoc and descriptive."), indent=2) + "\n")
print(result.round(3).to_string(index=False))
