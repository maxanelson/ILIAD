"""Additional descriptive checks for ILIAD. Run from the repository root."""
from pathlib import Path
import argparse
import json
import runpy

import numpy as np
import pandas as pd
from scipy import sparse
import yaml

from iliad.eval import compute_spatial_inner_groups, evaluate_baseline_cv, evaluate_multimodal_cv
from iliad.preprocessing import normalize_rna_log1p_cp10k


def main(root, output):
    code = runpy.run_path(str(root / "scripts/06_sanity_checks.py"))
    targets = code["TARGETS"]
    data = root / "data/processed"
    split = json.loads((data / "splits/spatial_cv.json").read_text())
    ids = [row["spot_id"] for row in split["spots"]]
    qc = pd.read_csv(data / "spatial_cite/spot_qc.csv").set_index("spot_id").loc[ids]
    y = np.log1p(qc[targets].div(qc.protein_umis, axis=0) * 1e4)
    totals = qc.protein_umis.to_numpy()
    cfg = yaml.safe_load((root / "configs/datasets.yaml").read_text())
    adt = code["load_spatial_cite_adts"](root, cfg, ids, totals)
    other = totals - qc[targets].sum(axis=1).to_numpy()
    assert (other > 0).all()
    panel = code["LINEAGE_ADT_18"]
    original = adt[panel].to_numpy()
    revised = np.log1p(np.expm1(original) * (totals / other)[:, None])
    predictions = {}
    for name, x in [("B0_lineage_adt_18", original), ("ADT18_without_targets_in_total", revised)]:
        _, predictions[name], _ = evaluate_baseline_cv(ids, x, panel, y, targets, split["folds"])
    ct = pd.read_csv(data / "deconvolution/spatial_cite_mixtures.csv", index_col=0).loc[ids]
    genes = pd.read_csv(data / "rna/gene_mapping.csv", keep_default_na=False).gene.tolist()
    spots = pd.Index((data / "rna/spatial_cite_spots.txt").read_text().splitlines())
    order = spots.get_indexer(ids)
    assert (order >= 0).all()
    rna = normalize_rna_log1p_cp10k(sparse.load_npz(data / "rna/spatial_cite_counts.npz").tocsr()[order])
    _, predictions["B0_plus_rna_pc20"], _, _ = evaluate_multimodal_cv(
        lambda: code["CellTypePlusRNAPCsBaseline"](n_pcs=20), ids, ct, ct.columns,
        rna, genes, y, targets, split["folds"])
    base = pd.read_csv(data / "baseline/oof_predictions.csv").pivot(
        index="spot_id", columns="target", values="predicted").loc[ids, targets]
    blocks = compute_spatial_inner_groups(qc[["x_um","y_um"]].to_numpy(), block_size_um=500)
    total = ((y-y.mean())**2).sum()
    reference = pd.read_csv(root / "results/tables/04_sanity_checks/aim1_composition_controls.csv")
    m1 = pd.read_csv(data / "phase3/M1_elastic_net_oof_predictions.csv")
    predictions["M1_elastic_net"] = m1.pivot(
        index="spot_id", columns="target", values="predicted").loc[ids, targets].to_numpy()
    results = []
    draws = np.random.default_rng(42).integers(0, 25, (2000, 25))
    def sums(frame):
        return frame.groupby(blocks).sum().to_numpy()[draws].sum(axis=1)
    counts = np.bincount(blocks)[draws].sum(axis=1)[:, None]
    resampled_total = sums(y**2) - sums(y)**2 / counts
    for name, pred in predictions.items():
        error = y - pred
        r2 = 1 - (error**2).sum()/total
        if name in reference.model.values:
            check = reference[reference.model == name].set_index("target").loc[targets]
            np.testing.assert_allclose(r2, check.r2, atol=1e-7)
        mean_gain = (((y-base).groupby(blocks).transform("mean")**2 -
                      error.groupby(blocks).transform("mean")**2).sum()/total)
        gain = (((y-base)**2 - error**2).sum()/total)
        mean_num = ((y-base).groupby(blocks).transform("mean")**2 -
                    error.groupby(blocks).transform("mean")**2)
        mean_boot = sums(mean_num) / resampled_total
        within_boot = sums((y-base)**2 - error**2 - mean_num) / resampled_total
        for j, t in enumerate(targets):
            results.append(dict(model=name, target=t, r2=r2[t], delta_r2=gain[t],
                                tile_means=mean_gain[t], within_tiles=gain[t]-mean_gain[t],
                                means_low=np.quantile(mean_boot[:,j], .025), means_high=np.quantile(mean_boot[:,j], .975),
                                within_low=np.quantile(within_boot[:,j], .025), within_high=np.quantile(within_boot[:,j], .975)))
    df = pd.DataFrame(results)
    print(df.round(5).to_string(index=False))
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "control_checks.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "checks")
    args = parser.parse_args()
    main(args.repo, args.out)
