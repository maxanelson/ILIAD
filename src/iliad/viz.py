"""Zero-dependency vector SVG figures for ILIAD diagnostics and publication panels."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_COLORS = {
    "B0_cell_type_ols": "#64748b",
    "M1_elastic_net": "#2563eb",
    "M2_kernel_elastic_net": "#d97706",
    "M3_inmf_elastic_net": "#059669",
}

MODEL_LABELS = {
    "B0_cell_type_ols": "B0: Cell-Type OLS",
    "M1_elastic_net": "M1: Cell-Type + Elastic Net",
    "M2_kernel_elastic_net": "M2: Kernel Elastic Net",
    "M3_inmf_elastic_net": "M3: Cell-Type iNMF + EN",
}


def _viridis_hex(t: float) -> str:
    """Lightweight Viridis-like perceptual colormap for continuous spatial maps."""
    stops = [
        (0.0, (68, 1, 84)),
        (0.25, (59, 82, 139)),
        (0.50, (33, 145, 140)),
        (0.75, (94, 201, 98)),
        (1.0, (253, 231, 37)),
    ]
    t = float(np.clip(t, 0.0, 1.0))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if t <= t1:
            u = (t - t0) / max(t1 - t0, 1e-9)
            rgb = tuple(int(round(c0[k] + u * (c1[k] - c0[k]))) for k in range(3))
            return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    return "#fde725"


def plot_aim1_ci_forest(ci_df: pd.DataFrame, out_path: Path) -> str:
    """Plot Aim 1 incremental Delta-R2 and Delta-Pearson with 95% spatial block-bootstrap CIs."""
    targets = ["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]
    models = ["M1_elastic_net", "M2_kernel_elastic_net", "M3_inmf_elastic_net"]
    width, height = 920, 440
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#0f172a;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="24" y="30" font-size="16" font-weight="700">Aim 1: Incremental Gain Over Calibrated B0 (95% Spatial Block-Bootstrap CIs)</text>',
        '<text x="24" y="49" font-size="11.5" fill="#475569">Primary 2D spatial CV (500 µm tiles, 150 µm buffer; 25 spatial blocks, 2,000 bootstrap replicates; log1p_cp10k ADT)</text>',
    ]

    panels = [
        ("delta_r2", "Incremental ΔR² vs. B0", 95, 435, -0.04, 0.14),
        ("delta_pearson", "Incremental ΔPearson r vs. B0", 510, 880, -0.04, 0.20),
    ]
    y_top, y_bot = 82, 375
    row_h = (y_bot - y_top) / len(targets)

    for metric, title, x0, x1, vmin, vmax in panels:
        def sx(val):
            return x0 + (float(np.clip(val, vmin, vmax)) - vmin) / (vmax - vmin) * (x1 - x0)

        parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="72" text-anchor="middle" font-size="13" font-weight="600">{escape(title)}</text>')
        parts.append(f'<rect x="{x0}" y="{y_top}" width="{x1 - x0}" height="{y_bot - y_top}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')

        # Vertical ticks and zero reference line
        ticks = np.linspace(vmin, vmax, 5)
        for tv in ticks:
            tx = sx(tv)
            parts.append(f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle" font-size="10.5" fill="#475569">{tv:+.2f}</text>')
        zx = sx(0.0)
        parts.append(f'<line x1="{zx:.1f}" y1="{y_top}" x2="{zx:.1f}" y2="{y_bot}" stroke="#334155" stroke-width="1.4" stroke-dasharray="4,3"/>')

        for ti, target in enumerate(targets):
            yc = y_top + (ti + 0.5) * row_h
            if x0 < 200:
                parts.append(f'<text x="{x0 - 12}" y="{yc + 4:.1f}" text-anchor="end" font-size="12" font-weight="600">{escape(target)}</text>')
            if ti > 0:
                gy = y_top + ti * row_h
                parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            for mi, mname in enumerate(models):
                row = ci_df[(ci_df["target"] == target) & (ci_df["model"] == mname)].iloc[0]
                yo = yc + (mi - 1) * 14
                val = float(row[metric])
                lo = float(row[f"{metric}_ci_low"])
                hi = float(row[f"{metric}_ci_high"])
                col = MODEL_COLORS[mname]
                parts.append(f'<line x1="{sx(lo):.1f}" y1="{yo:.1f}" x2="{sx(hi):.1f}" y2="{yo:.1f}" stroke="{col}" stroke-width="2.2"/>')
                parts.append(f'<line x1="{sx(lo):.1f}" y1="{yo - 3.5:.1f}" x2="{sx(lo):.1f}" y2="{yo + 3.5:.1f}" stroke="{col}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{sx(hi):.1f}" y1="{yo - 3.5:.1f}" x2="{sx(hi):.1f}" y2="{yo + 3.5:.1f}" stroke="{col}" stroke-width="1.6"/>')
                parts.append(f'<circle cx="{sx(val):.1f}" cy="{yo:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1"/>')

    # Legend
    lx = 95
    ly = 418
    for mname in models:
        col = MODEL_COLORS[mname]
        parts.append(f'<circle cx="{lx}" cy="{ly - 4}" r="4.5" fill="{col}"/>')
        parts.append(f'<text x="{lx + 10}" y="{ly}" font-size="11.5">{escape(MODEL_LABELS[mname])}</text>')
        lx += 245

    parts.append("</svg>")
    svg = "\n".join(parts) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return svg


def plot_phase4_sprox_transfer(transfer_df: pd.DataFrame, out_path: Path, scaling_mode: str = "unsupervised_rna_aligned") -> str:
    """Plot Aim 2 zero-shot Sprox-seq Spearman rho with 95% spatial block-bootstrap CIs per section."""
    sections = [("A1", "A1 (Donor 1)"), ("B1", "B1 (Donor 1)"), ("D1", "D1 (Donor 2)")]
    targets = ["VCAM1", "CD23", "ICAM1", "PD-L2", "CD86"]
    models = ["B0_cell_type_ols", "M1_elastic_net", "M2_kernel_elastic_net", "M3_inmf_elastic_net"]
    sub = transfer_df[transfer_df["scaling_mode"] == scaling_mode]

    width, height = 980, 460
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#0f172a;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="24" y="30" font-size="16" font-weight="700">Aim 2: Zero-Shot External Transfer to Sprox-seq (Spearman ρ, 95% Spatial Block-Bootstrap CIs)</text>',
        f'<text x="24" y="49" font-size="11.5" fill="#475569">Models frozen on Spatial-CITE-seq (zero Sprox-seq protein labels used); scaling={escape(scaling_mode)}</text>',
    ]

    vmin, vmax = -0.25, 0.55
    y_top, y_bot = 82, 390
    row_h = (y_bot - y_top) / len(targets)
    panel_w = 270
    starts = [95, 395, 695]

    for (sec, title), x0 in zip(sections, starts):
        x1 = x0 + panel_w

        def sx(val):
            return x0 + (float(np.clip(val, vmin, vmax)) - vmin) / (vmax - vmin) * (x1 - x0)

        parts.append(f'<text x="{(x0 + x1) / 2:.1f}" y="72" text-anchor="middle" font-size="13" font-weight="600">{escape(title)}</text>')
        parts.append(f'<rect x="{x0}" y="{y_top}" width="{panel_w}" height="{y_bot - y_top}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        for tv in (-0.2, 0.0, 0.2, 0.4):
            tx = sx(tv)
            parts.append(f'<line x1="{tx:.1f}" y1="{y_top}" x2="{tx:.1f}" y2="{y_bot}" stroke="#e2e8f0" stroke-width="1"/>')
            parts.append(f'<text x="{tx:.1f}" y="{y_bot + 16}" text-anchor="middle" font-size="10.5" fill="#475569">{tv:+.1f}</text>')
        zx = sx(0.0)
        parts.append(f'<line x1="{zx:.1f}" y1="{y_top}" x2="{zx:.1f}" y2="{y_bot}" stroke="#334155" stroke-width="1.3" stroke-dasharray="4,3"/>')

        for ti, target in enumerate(targets):
            yc = y_top + (ti + 0.5) * row_h
            if x0 == starts[0]:
                parts.append(f'<text x="{x0 - 12}" y="{yc + 4:.1f}" text-anchor="end" font-size="12" font-weight="600">{escape(target)}</text>')
            if ti > 0:
                gy = y_top + ti * row_h
                parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x1}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            for mi, mname in enumerate(models):
                row = sub[(sub["section"] == sec) & (sub["target"] == target) & (sub["model"] == mname)].iloc[0]
                yo = yc + (mi - 1.5) * 11.5
                val, lo, hi = float(row["spearman"]), float(row["spearman_ci_low"]), float(row["spearman_ci_high"])
                col = MODEL_COLORS[mname]
                parts.append(f'<line x1="{sx(lo):.1f}" y1="{yo:.1f}" x2="{sx(hi):.1f}" y2="{yo:.1f}" stroke="{col}" stroke-width="2"/>')
                parts.append(f'<circle cx="{sx(val):.1f}" cy="{yo:.1f}" r="3.6" fill="{col}" stroke="#ffffff" stroke-width="0.9"/>')

    lx, ly = 95, 438
    for mname in models:
        col = MODEL_COLORS[mname]
        parts.append(f'<circle cx="{lx}" cy="{ly - 4}" r="4.2" fill="{col}"/>')
        parts.append(f'<text x="{lx + 10}" y="{ly}" font-size="11.5">{escape(MODEL_LABELS[mname])}</text>')
        lx += 215

    parts.append("</svg>")
    svg = "\n".join(parts) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return svg


def plot_spatial_maps_comparison(
    coords_grid: np.ndarray,
    panels: list[tuple[str, np.ndarray]],
    title: str,
    out_path: Path,
) -> str:
    """Plot side-by-side 50x50 Spatial-CITE-seq tissue maps (Observed vs B0 vs M1)."""
    cell = 5.0
    pad_top, pad_left, gap = 64, 24, 28
    grid_px = 50 * cell
    width = int(pad_left * 2 + len(panels) * grid_px + (len(panels) - 1) * gap)
    height = int(pad_top + grid_px + 34)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;fill:#0f172a;}</style>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{pad_left}" y="26" font-size="15" font-weight="700">{escape(title)}</text>',
    ]

    for idx, (subtitle, values) in enumerate(panels):
        x0 = pad_left + idx * (grid_px + gap)
        y0 = pad_top
        parts.append(f'<text x="{x0 + grid_px / 2:.1f}" y="{y0 - 10}" text-anchor="middle" font-size="12" font-weight="600">{escape(subtitle)}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{grid_px}" height="{grid_px}" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1"/>')
        lo, hi = np.quantile(values, [0.02, 0.98])
        denom = max(float(hi - lo), 1e-9)
        for (gx, gy), val in zip(coords_grid, values):
            px = x0 + (int(gx) - 1) * cell
            py = y0 + (int(gy) - 1) * cell
            fill = _viridis_hex((float(val) - lo) / denom)
            parts.append(f'<rect x="{px:.1f}" y="{py:.1f}" width="{cell}" height="{cell}" fill="{fill}"/>')

    parts.append("</svg>")
    svg = "\n".join(parts) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(svg, encoding="utf-8")
    return svg
