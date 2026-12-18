"""Refit frozen models and check section-level rank correlations without replacing results."""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import yaml

from iliad.transfer import load_sprox_pla, SPROX_TARGET_NAMES

root = Path.cwd()
code = runpy.run_path(str(root / "scripts/05_zero_shot_transfer.py"))
train = code["load_full_spatial_cite"](root)
exp = yaml.safe_load((root / "configs/experiments.yaml").read_text())
cfg = yaml.safe_load((root / "configs/datasets.yaml").read_text())["sprox"]
models = code["fit_frozen_aim1_models"](train, exp)
results = pd.read_csv(root / "results/tables/03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv")
saved = results[results.scaling_mode == "train_frozen"].set_index(["section", "model", "target"])
rows = []
for section, params in cfg["sections"].items():
    spots, weights, rna = code["load_sprox_section_inputs"](root, section, train["ct_names"])
    pla = load_sprox_pla(root / "data/raw" / cfg["archive"], section, params, cfg["pla_probes"], spots)
    observed = pla["protein_log1p_cp10k"]
    for name, model in models.items():
        if name == "B0_cell_type_ols":
            predicted = model.predict(weights, feature_names=train["ct_names"])
        else:
            predicted = model.predict(weights, rna, cell_type_names=train["ct_names"], gene_names=train["gene_names"])
        for j, t in enumerate(train["target_names"]):
            value = spearmanr(observed[SPROX_TARGET_NAMES[t]], predicted[:, j]).statistic
            rows.append(dict(section=section, model=name, target=t, recomputed=value,
                             reported=saved.at[(section, name, t), "spearman"]))
    del rna

df = pd.DataFrame(rows)
print("Largest absolute difference", abs(df.recomputed-df.reported).max(), flush=True)
np.testing.assert_allclose(df.recomputed, df.reported, atol=1e-6)
out = Path(__file__).resolve().parent / "checks"
out.mkdir(exist_ok=True)
df.to_csv(out / "frozen_transfer.csv", index=False)
print("Verified", len(df), "frozen transfer scores.")
