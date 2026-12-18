"""Check the report against saved predictions. Run with the ILIAD environment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from iliad.eval import block_bootstrap_ci, compute_spatial_inner_groups


def audit(root):
    inputs = root / "data/processed"
    tables = root / "results/tables"
    qc = pd.read_csv(inputs / "spatial_cite/spot_qc.csv").set_index("spot_id")
    blocks = compute_spatial_inner_groups(qc[["x_um", "y_um"]].to_numpy(), block_size_um=500)
    assert len(np.unique(blocks)) == 25
    saved = pd.read_csv(tables / "02_aim1_spatial_cite/phase3_bootstrap_ci.csv")
    paired, scales = [], []
    for target, group in saved.groupby("target"):
        obs = np.log1p(1e4 * qc[target] / qc.protein_umis)
        total = ((obs - obs.mean()) ** 2).sum()
        base = None
        for model in sorted(group.model):
            path = ("baseline/oof_predictions.csv" if model.startswith("B0")
                    else f"phase3/{model}_oof_predictions.csv")
            frame = pd.read_csv(inputs / path)
            rows = frame[frame.target == target].set_index("spot_id").loc[qc.index]
            np.testing.assert_allclose(obs, rows.observed)
            assert rows.groupby(blocks).fold.nunique().eq(1).all()
            metrics = block_bootstrap_ci(obs, rows.predicted, blocks,
                                         baseline_predicted=base, n_bootstrap=2000, random_seed=42)
            reference = group[group.model == model].iloc[0]
            for key, value in metrics.items():
                np.testing.assert_allclose(value, reference[key], atol=1e-9,
                                           err_msg=f"{model} {target} {key}")
            paired.append(dict(split=reference.split, model=model, target=target, **metrics))
            error = obs - rows.predicted
            mean_error = error.groupby(blocks).transform("mean")
            between = (mean_error**2).sum() / total
            within = ((error - mean_error)**2).sum() / total
            np.testing.assert_allclose(1 - between - within, metrics["r2"])
            if base is None:
                base, b0_between, b0_within = rows.predicted, between, within
                base_folds = rows.fold
            else:
                np.testing.assert_array_equal(rows.fold, base_folds)
                scales.append(dict(target=target, model=model, delta_r2=metrics["delta_r2"],
                                   tile_means=b0_between-between, within_tiles=b0_within-within,
                                   tiles_improved=int(((obs-base)**2-error**2).groupby(blocks).sum().gt(0).sum())))
    zs = pd.read_csv(tables / "03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv")
    aligned = zs[zs.scaling_mode == "unsupervised_rna_aligned"]
    for section, group in aligned.groupby("section"):
        df = pd.read_csv(inputs / f"phase4/sprox_{section}_zero_shot_predictions.csv")
        for row in group.itertuples():
            assert len(df) == row.n_spots
            value = spearmanr(df[f"obs_{row.target}_cp10k"], df[f"pred_{row.model}_{row.target}"]).statistic
            np.testing.assert_allclose(value, row.spearman, atol=1e-9)
    print(f"Verified {len(paired)} primary model-target rows and {len(aligned)} aligned correlations.")
    return pd.DataFrame(paired), pd.DataFrame(scales)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "checks")
    args = parser.parse_args()
    estimates, breakdown = audit(args.repo)
    args.out.mkdir(parents=True, exist_ok=True)
    estimates.to_csv(args.out / "primary_bootstrap.csv", index=False)
    breakdown.to_csv(args.out / "tile_decomposition.csv", index=False)
    print(breakdown.round(5).to_string(index=False))
