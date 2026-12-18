#!/usr/bin/env python3
"""Regenerate the report figures as vector PDFs from the ILIAD results and processed spot predictions.

Usage (from anywhere, needs matplotlib + pandas + numpy):
    python make_figures.py --repo /path/to/ILIAD --out figures/

Reads only files already in results/tables and data/processed; fits nothing.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Categorical slots 1-3 of the reference palette (validated all-pairs for CVD).
C_BLUE, C_ORANGE, C_AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({
    "font.family": "cmr10",  # Computer Modern, to match the LaTeX body
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 9,
    "axes.edgecolor": INK2,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

TARGETS = ["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]
MODEL_LABEL = {
    "M1_elastic_net": "M1 (elastic net)",
    "M2_kernel_elastic_net": "M2 (kernel)",
    "M3_inmf_elastic_net": "M3 (iNMF)",
}
MODEL_COLOR = {
    "M1_elastic_net": C_BLUE,
    "M2_kernel_elastic_net": C_ORANGE,
    "M3_inmf_elastic_net": C_AQUA,
}
MODEL_MARKER = {"M1_elastic_net": "o", "M2_kernel_elastic_net": "s", "M3_inmf_elastic_net": "^"}


def fig_aim1_forest(repo: Path, out: Path) -> None:
    df = pd.read_csv(repo / "results/tables/02_aim1_spatial_cite/phase3_bootstrap_ci.csv")
    df = df[df["model"] != "B0_cell_type_ols"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True)
    offsets = {"M1_elastic_net": -0.22, "M2_kernel_elastic_net": 0.0, "M3_inmf_elastic_net": 0.22}
    for ax, (metric, label) in zip(
        axes, [("delta_r2", r"$\Delta R^2$ relative to B0"), ("delta_pearson", r"$\Delta r$ relative to B0")]
    ):
        ax.axvline(0, color=INK2, lw=0.6)
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for model, off in offsets.items():
            sub = df[df["model"] == model].set_index("target").loc[TARGETS]
            y = np.arange(len(TARGETS)) + off
            lo = sub[metric] - sub[f"{metric}_ci_low"]
            hi = sub[f"{metric}_ci_high"] - sub[metric]
            ax.errorbar(
                sub[metric], y, xerr=[lo, hi], fmt=MODEL_MARKER[model], ms=4, lw=1.0, capsize=0,
                color=MODEL_COLOR[model], mec="white", mew=0.5, label=MODEL_LABEL[model],
            )
        ax.set_xlabel(label)
        ax.set_yticks(np.arange(len(TARGETS)))
        ax.set_yticklabels(TARGETS)
    axes[0].invert_yaxis()  # shared y: invert once
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.2)
    fig.tight_layout()
    fig.savefig(out / "fig_aim1_delta_ci.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_spatial_maps(repo: Path, out: Path) -> None:
    qc = pd.read_csv(repo / "data/processed/spatial_cite/spot_qc.csv").set_index("spot_id")
    b0 = pd.read_csv(repo / "data/processed/baseline/oof_predictions.csv")
    m1 = pd.read_csv(repo / "data/processed/phase3/M1_elastic_net_oof_predictions.csv")
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.5))
    for r, target in enumerate(["VCAM1", "CD23"]):
        tb0 = b0[b0["target"] == target].set_index("spot_id")
        tm1 = m1[m1["target"] == target].set_index("spot_id")
        panels = [
            ("Observed", tm1["observed"]),
            ("B0 (held out)", tb0["predicted"]),
            ("M1 (held out)", tm1["predicted"]),
        ]
        for c, (title, series) in enumerate(panels):
            ax = axes[r, c]
            ids = series.index
            v = series.to_numpy(dtype=float)
            ranks = pd.Series(v).rank(pct=True).to_numpy()  # per-panel percentile
            gx = qc.loc[ids, "x_grid"].to_numpy() - qc["x_grid"].min()
            gy = qc.loc[ids, "y_grid"].to_numpy() - qc["y_grid"].min()
            img = np.full((gy.max() + 1, gx.max() + 1), np.nan)
            img[gy, gx] = ranks
            ax.imshow(img, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(title, fontsize=9, color=INK)
            if c == 0:
                ax.set_ylabel(target, fontsize=9, color=INK)
    sm = plt.cm.ScalarMappable(cmap="Blues", norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("Within-panel percentile", fontsize=9)
    cb.outline.set_linewidth(0.4)
    fig.savefig(out / "fig_spatial_maps.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    fig_aim1_forest(a.repo, a.out)
    fig_spatial_maps(a.repo, a.out)
    print("wrote", sorted(x.name for x in a.out.glob("*.pdf")))


if __name__ == "__main__":
    main()
