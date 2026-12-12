# ILIAD Results Directory

Start with **[FINDINGS_AND_OVERVIEW.md](FINDINGS_AND_OVERVIEW.md)** for the full methodological overview, summary tables, figures, and biological interpretation across Aim 1 and Aim 2.

## Directory Layout

```text
results/
├── README.md                                 # Directory index & provenance map
├── FINDINGS_AND_OVERVIEW.md                  # Shareable methods, tables, figures, & biological synthesis
├── figures/
│   ├── fig1_aim1_delta_ci.svg                # Aim 1 ΔR² & ΔPearson forest plot (95% spatial block-bootstrap CIs)
│   ├── fig2_phase4_sprox_transfer.svg        # Aim 2 zero-shot Sprox-seq Spearman ρ (95% CIs across A1, B1, D1)
│   ├── fig3_spatial_map_vcam1.svg            # Spatial-CITE-seq 50x50 observed vs. B0 vs. M1 OOF map (VCAM1)
│   └── fig4_spatial_map_cd23.svg             # Spatial-CITE-seq 50x50 observed vs. B0 vs. M1 OOF map (CD23)
└── tables/
    ├── 01_calibration/
    │   ├── deconvolution_benchmark.csv       # 4-estimator synthetic + independent non-target ADT benchmark
    │   └── baseline_cv_metrics.csv           # Deconvolution-based B0 cell-type OLS baseline on primary 2D 500 µm split
    ├── 02_aim1_spatial_cite/
    │   ├── phase3_cv_metrics.csv             # B0, M1, M2, M3 across all 3 spatial splits (R², ΔR², r, ρ, AUROC)
    │   ├── phase3_bootstrap_ci.csv           # 2,000-rep spatial block-bootstrap 95% CIs & p-values on primary split
    │   ├── phase3_target_gene_ablation.csv   # Cis target-encoding gene exclusion ablation
    │   └── phase3_inmf_top_genes.csv         # Top shared metagenes (W) of predictive iNMF factors (fold 0)
    ├── 03_aim2_sprox_transfer/
    │   ├── phase4_zero_shot_metrics.csv      # Zero-shot transfer on Sprox-seq A1, B1, D1 (95% CIs, both scaling modes)
    │   └── phase4_proximity_metrics.csv      # Exploratory canonical ligand-receptor PLA proximity correlations (95% CIs)
    └── 04_sanity_checks/
        ├── aim1_composition_controls.csv     # Stronger Aim 1 controls: B0+RNA PCs, oracle lineage-ADT baselines & beyond-control M1
        ├── aim1_composition_control_deltas.csv # Paired 25-tile spatial block-bootstrap deltas for Aim 1 controls
        ├── aim2_stronger_b0_transfer.csv     # Zero-shot Sprox-seq transfer of B0+RNA PCs vs B0 and M1
        ├── single_celltype_baselines.csv     # Post-hoc single deconvolved weight baselines vs B0, B0+PC20, M1
        ├── cis_mrna_detection.csv            # Own-mRNA detection rates and Spearman ρ with own protein across all 4 sections
        └── proximity_pair_share.csv          # Canonical PLA pair share of total ligand counts & observed abundance-vs-pair ρ
```

## Companion Audit Notebooks

- [`../notebooks/01_phase2_5_calibration_verification.ipynb`](../notebooks/01_phase2_5_calibration_verification.ipynb) — Deconvolution benchmark, target scaling, noise ceilings, and B0 verification.
- [`../notebooks/02_phase3_models_and_ablation.ipynb`](../notebooks/02_phase3_models_and_ablation.ipynb) — Aim 1 modeling suite, 3-split spatial sensitivity, target-gene ablation, and top iNMF programs.
- [`../notebooks/03_phase4_sprox_transfer.ipynb`](../notebooks/03_phase4_sprox_transfer.ipynb) — Spatial block-bootstrap 95% CIs, Aim 2 zero-shot Sprox-seq transfer, PLA proximity analysis, and rendered SVG figures.
