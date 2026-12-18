"""Build external-evaluation table bodies from the repository CSVs."""
from pathlib import Path
import argparse
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--repo", type=Path, default=Path.cwd())
tables = parser.parse_args().repo / "results/tables"
folder = Path(__file__).resolve().parent
zs = pd.read_csv(tables / "03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv")
pc = pd.read_csv(tables / "04_sanity_checks/aim2_stronger_b0_transfer.csv")
pairs = pd.read_csv(tables / "03_aim2_sprox_transfer/phase4_proximity_metrics.csv")
sections = ["A1", "B1", "D1"]
targets = ["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]


def fmt(x):
    return f"${x:.3f}$"


def row(*cells):
    return " & ".join(cells) + r" \\" + "\n"


extra = pd.read_csv(folder / "checks/fixed_scale_controls.csv")
extra = extra[extra.comparator == "B0_plus_rna_pc20"].set_index(["section", "target"])
fixed, aligned, differences, proximity = [], [], [], []


def change(d, value, low, high):
    return f"${d[value]:+.3f}\\ [{d[low]:.3f},\\,{d[high]:.3f}]$"


for section in sections:
    scored = zs[zs.section == section]
    for model in sorted(scored.model.unique()):
        data = scored[scored.model == model].pivot(index="target", columns="scaling_mode", values="spearman")
        name = section if model.startswith("B0") else ""
        fixed.append(row(name, model[:2], *[fmt(data.at[t, "train_frozen"]) for t in targets]))
        aligned.append(row(name, model[:2], *[fmt(data.at[t, "unsupervised_rna_aligned"]) for t in targets]))
    pcs = pc[(pc.section == section) & (pc.model == "B0_plus_rna_pc20") &
             (pc.baseline == "B0_cell_type_ols")].set_index("target")
    fixed.append(row("", r"\pc", *[fmt(extra.at[(section, t), "spearman"]) for t in targets]))
    aligned.append(row("", r"\pc", *[fmt(pcs.at[t, "spearman"]) for t in targets]))
    frozen = scored[(scored.scaling_mode == "train_frozen") & (scored.model == "M1_elastic_net")].set_index("target")
    differences.append(row(section, "B0", *[change(frozen.loc[t], "delta_spearman", "delta_spearman_ci_low",
                                                   "delta_spearman_ci_high") for t in targets[:3]]))
    differences.append(row("", r"\pc", *[change(extra.loc[(section, t)], "m1_minus", "low", "high")
                                         for t in targets[:3]]))
    if section != sections[-1]:
        for body in (fixed, aligned, differences):
            body.append("\\midrule\n")
for name, group in pairs.groupby("proximity_pair"):
    v = group.pivot(index="section", columns="model", values="spearman")
    proximity.append(row(name.replace("PDL2", "PD-L2").replace(":", "--"), *[
        fmt(v.at[s, m]) for s in sections for m in ("B0_cell_type_ols", "M1_elastic_net")]))
for name, body in [("transfer_fixed", fixed), ("transfer_aligned", aligned),
                   ("differences", differences), ("proximity", proximity)]:
    (folder / (name + ".tex")).write_text("".join(body) + "\\bottomrule\n")
