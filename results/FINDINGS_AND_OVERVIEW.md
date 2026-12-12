# ILIAD — Methods, Results & Biological Interpretation

**Project:** ILIAD (*Interpretable LIgand Analysis of Datasets*)  
**Verification Status:** 28 / 28 automated unit tests passing (`tests/`), covering leakage prevention, deconvolution identifiability, spatial buffer geometry, block-bootstrap confidence intervals, and PLA probe remapping.

---

## 1. Scientific Questions & Experimental Design

ILIAD evaluates two coupled questions in human palatine tonsil spatial multi-omics:
1. **Aim 1 (Within-Tissue Attribution):** How much signaling-ligand surface protein variation can spatial RNA recover **beyond estimated cell-type composition**—and how much of any gain persists under stronger RNA-PC and oracle protein-measured composition controls?
2. **Aim 2 (Zero-Shot Cross-Technology Transfer):** Do models fitted strictly on Spatial-CITE-seq antibody-derived tags (ADTs) transfer **zero-shot** across donors and technologies to Sprox-seq proximity ligation assay (PLA) protein abundance and exploratory ligand–receptor proximity counts?

### Datasets & Shared Feature Space
- **Training / Cross-Validation Cohort — Spatial-CITE-seq (Liu et al., *Nat. Biotechnol.* 2023; `GSE213264`):** `2,492` paired pixels on a `50 × 50` DBiT-seq microfluidic grid (`25 µm` channels + `25 µm` PDMS walls = `50 µm` center-to-center pitch across a `2.5 × 2.5 mm` region); `28,417` RNA genes (`3,130` median shared-gene UMIs/pixel) and `283` ADTs. One tonsil section from one donor.
- **Locked External Transfer Cohort — Sprox-seq (Wang et al., 2026; `GSE304749`):** Three 10x Visium human tonsil sections (`55 µm` spots, `13,408–14,839` median shared-gene UMIs/spot) across two donors—`A1` (`3,218` spots) and `B1` (`3,204` spots) from Donor 1, and `D1` (`2,665` spots) from Donor 2—with `38,606` RNA features and `32` PLA proteins (`528` filtered proximity pairs after applying verified `VCAM1_B -> CD40_A`, `CD29_B -> CD279_A`, `LFA1_B -> CD11a_A` left-probe swaps and excluding `HLADPRQ`). **Zero Sprox-seq protein labels enter training, deconvolution, feature selection, or scaling.**
- **Harmonized Transcriptome & Targets:** `17,597` unambiguous shared RNA genes across all four sections, evaluated on five shared membrane-bound signaling ligands (`VCAM1`, `CD23`, `ICAM1`, `PD-L2`, `CD86`).

---

## 2. Methods Overview

### 2.1 Reference-Based RNA Deconvolution (Confounding Control)
- **Independent Reference:** Crowell & Pascual-Reguant human tonsil reference (`mtx.rds`, Zenodo `16782547`; `37,378` genes × `14` cell types: `DC`, `FDC`, `GCBC`, `ILC`, `NBC/MBC`, `PC`, `PDC`, `TC_CD4`, `TC_CD8`, `epi`, `gran`, `macro`, `mast`, `mono`).
- **Marker Selection:** Unweighted linear NNLS across all `16,429` overlapping genes collapsed 8 of 14 cell types (including T cells and naive/memory B cells) to zero due to L2 dominance and cross-platform capture shift of `MALAT1`, ribosomal (`RP[SL]*`), mitochondrial (`MT-*`), and immunoglobulin (`IG*`) transcripts. We exclude the five target-encoding mRNAs (`PDCD1LG2`, `CD86`, `VCAM1`, `ICAM1`, `FCER2`) and `206` hyper-abundant technical/housekeeping/IG genes, normalize columns on the full clean reference, and select `1,500` lineage-informative reference markers ranked by fold-change over the across-cell-type median while preserving full clean-transcriptome column scaling.
- **Estimator Selection & Caveats:** Four nonnegative estimators—unweighted NNLS (`nnls`), inverse-mean variance-weighted NNLS (`varw_nnls`), additive Poisson MLE via EM multiplicative updates (`poisson_mle`), and additive Negative Binomial MLE (`nb_mle`, $\alpha = 0.5$, Poisson warm-start + bound-constrained L-BFGS-B)—were benchmarked on synthetic mixtures and eight independent non-target lineage ADTs (`CD3`, `CD4`, `IgD`, `CD10`, `CD38`, `CD21`, `CD324`, `CD326`). `poisson_mle` achieved the highest accuracy on clean synthetic Poisson mixtures and the highest mean correlation with non-target lineage ADTs, though **by a small margin** (`mean ρ = 0.109` vs. `0.087–0.099`), while `nb_mle` performed better under simulated platform shift (`MAE = 0.0201` vs. `0.0256`). Across all estimators, agreement with independent lineage proteins in Spatial-CITE-seq is **weak** ($\rho \approx 0.1\text{–}0.3$), reflecting noisy per-pixel composition estimates at `~3.1k` shared UMIs per `25 µm` pixel. Mean weights across platforms (`NBC/MBC` 22–29%, `GCBC` 19–26%, `FDC` 16–20%, `TC_CD4` 13–16%, `macro` 8–12%, `PC` 4–7%) include a `~20%` `FDC` share that is **implausible as a cell fraction** (likely absorbing stromal/ambient RNA). Weights must therefore be read as noisy relative RNA-pool shares rather than calibrated cell fractions.

### 2.2 Target Normalization & Signal-to-Noise Stratification
- Total ADT UMIs vary 25-fold across Spatial-CITE-seq pixels (`751` to `19,027`), driving $r = 0.69\text{–}0.77$ correlation between raw `log1p(ADT)` and capture depth. Targets are normalized per pixel to counts-per-10k, $y_{i,p} = \log(1 + 10^4 c_{i,p} / \sum_q c_{i,q})$ (`log1p_cp10k`), removing capture-depth confounding while preserving exact zeros (avoiding the per-spot CLR artifact where zeros inherit $-\overline{\log(1+\text{ADT})}$).
- Empirical 4-neighbor spatial autocorrelation (Moran's $I$) and approximate delta-method Poisson shot-noise ceilings stratify the panel into **high-SNR structured targets** (`VCAM1`: median 49 UMIs, Moran's $I = 0.842$, ceiling $0.968$; `CD23`: median 19, $I = 0.693$, ceiling $0.913$), **moderate-SNR** (`ICAM1`: median 9, $I = 0.214$, ceiling $0.703$), and **sparse/shot-noise-limited targets** (`PD-L2`: median 1, $I = 0.118$, ceiling $0.565$; `CD86`: 81% zero, max 4 UMIs, $I = 0.030$, ceiling $0.501$).

### 2.3 Spatial Cross-Validation & Block-Bootstrap Uncertainty
- Based on the empirical spatial correlogram (`RNA_PC1` decays from $+0.607$ at $50\ \mu\text{m}$ to $+0.238$ at $150\ \mu\text{m}$), three 5-fold buffered spatial CV manifests are evaluated identically:
  1. **Primary (`primary_2d_500um`):** Buffered 2D `500 × 500 µm` tiles with a `150 µm` Euclidean buffer (`158 µm` min train–val gap; `~1,465` train / `~498` val / `~528` buffer pixels per fold).
  2. **Fine-scale 2D sensitivity (`fine_2d_300um`):** `300 × 300 µm` tiles, `75 µm` buffer (`100 µm` min gap; `~1,623` train).
  3. **Extrapolation stress test (`strips_500um`):** Contiguous `500 µm` vertical bands, `200 µm` buffer (`250 µm` min gap; `~1,674` train).
- **Uncertainty Quantification:** Paired **spatial block-bootstrap 95% confidence intervals** (`2,000` replicates resampling the `25` non-overlapping 2D spatial tiles in Spatial-CITE-seq or a `5 × 5` coordinate grid per Sprox-seq section) quantify test-set uncertainty and one-sided empirical $p$-values ($H_1: \Delta > 0$, $p = (1 + \#\{\Delta \le 0\}) / 2001$). Because $1/2001 \approx 0.0005$ is the bootstrap floor, values at the floor are reported as $p < 0.001$.

### 2.4 Model Suite & Stronger Composition Controls (Strict Inside-Fold Preprocessing)
All feature screening (`FoldRNAPreprocessor`: `log1p_cp10k` RNA, training-fold variance screening, `StandardScaler`), PCA, and hyperparameter selection (4-fold spatially grouped inner CV) occur strictly inside each training fold:
- **`B0_cell_type_ols`:** Ordinary least squares on the 14 `poisson_mle` RNA-mixture weights (target genes excluded).
- **`M1_elastic_net` (`CellTypeElasticNet`):** Unpenalized deconvolution-based `B0` control plus Elastic Net ($\rho \in \{0.1, 0.5, 0.9\}$) on the top `2,000` standardized training-fold HVGs predicting `B0` residuals ($\hat{y} = \hat{f}_{B0}(w_{\text{ct}}) + X_{\text{RNA}}\hat{\theta}$), preventing L1 shrinkage from starving cell-type control.
- **`M2_kernel_elastic_net` (`KernelElasticNet`):** `B0` control + 50-PC standardized RNA + cell-type concatenation mapped through a 200-landmark RBF Nyström kernel ($\gamma$ and Elastic Net penalties tuned via inner spatial CV).
- **`M3_inmf_elastic_net` (`CellTypeINMFModel`):** Cell-type-aware Integrative NMF ($K = 20$ factors across $D = 5$ KMeans cell-type niches, $\lambda = 5.0$) decomposing `1,500` nonnegative `log1p_cp10k` HVGs into shared gene programs ($W \ge 0$) and niche-specific shifts ($V_d \ge 0$), projected via exact Cholesky-reduced NNLS into supervised Elastic Net on `B0` residuals.
- **Stronger Aim 1 Composition Controls (`scripts/06_sanity_checks.py`):** To test whether `M1`'s gain over deconvolution-based `B0` reflects signal beyond true cell-type composition or mainly compensation for noisy deconvolution, we evaluate: (a) **`B0_plus_rna_pc10` / `B0_plus_rna_pc20`** (OLS on 14 `poisson_mle` weights + top 10 or 20 training-fold RNA PCs) and **`M1_beyond_rna_pc20`** (Elastic Net on 2,000 HVGs fitted to `B0_plus_rna_pc20` residuals); and (b) **oracle protein-measured composition baselines** using non-target lineage ADTs measured in the same pixel (`B0_lineage_adt_8`: the 8 benchmark lineage ADTs; `B0_lineage_adt_7_no_cd21`: excluding `CD21`; `B0_lineage_adt_18`: 18 canonical non-target tonsil lineage ADTs) plus **`M1_beyond_lineage_adt_8` / `M1_beyond_lineage_adt_18`** (2,000-gene RNA Elastic Net fitted to the oracle ADT baseline residuals).

---

## 3. Results Tables

### Table 1 — Deconvolution Estimator Benchmark (`tables/01_calibration/deconvolution_benchmark.csv`)

| Estimator | Synthetic Poisson MAE ($r$) | Synthetic NB + Platform Shift MAE ($r$) | Active Cell Types | Mean Non-Target ADT $\rho$ | `TC_CD4` vs. CD3 | `GCBC` vs. CD10 | `epi` vs. E-Cadherin |
|---|---:|---:|---:|---:|---:|---:|---:|
| `nnls` (markers) | 0.0217 (0.932) | 0.0546 (0.715) | 13 / 14 | +0.087 | +0.123 | +0.095 | +0.158 |
| `varw_nnls` | 0.0222 (0.929) | 0.0246 (0.928) | 14 / 14 | +0.095 | +0.077 | +0.175 | +0.287 |
| **`poisson_mle` (selected)** | **0.0140 (0.971)** | 0.0256 (0.920) | **14 / 14** | **+0.109** | +0.130 | +0.206 | +0.265 |
| `nb_mle` ($\alpha = 0.5$) | 0.0154 (0.965) | **0.0201 (0.951)** | 14 / 14 | +0.099 | **+0.134** | **+0.214** | +0.228 |

---

### Table 2 — Aim 1 Primary Spatial CV Results & 95% Block-Bootstrap CIs (`tables/02_aim1_spatial_cite/phase3_bootstrap_ci.csv`)
*Pooled out-of-fold evaluation on `primary_2d_500um` (`25` `500 µm` blocks, `2,000` paired bootstrap replicates, `log1p_cp10k` ADT). Fold-averaged $R^2$ is systematically lower than pooled $R^2$ (e.g., `M1` `VCAM1` `0.032` vs. `0.097`; `CD23` `-0.084` vs. `0.003`; see `phase3_cv_metrics.csv` and Table 3b). Values at the bootstrap floor ($1/2001$) are reported as `<0.001`.*

| Target | Model | Pooled $R^2$ [95% CI] | $\Delta R^2$ vs. B0 [95% CI] ($p$) | Pearson $r$ [95% CI] | $\Delta r$ vs. B0 [95% CI] ($p$) | Spearman $\rho$ [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| **VCAM1** | `B0_cell_type_ols` | +0.025 [-0.088, +0.078] | — | +0.210 [+0.101, +0.304] | — | +0.226 [+0.106, +0.326] |
| | **`M1_elastic_net`** | **+0.097** [-0.021, +0.164] | **+0.072 [+0.034, +0.116] (<0.001)** | **+0.333 [+0.234, +0.421]** | **+0.123 [+0.071, +0.175] (<0.001)** | **+0.353 [+0.240, +0.443]** |
| | `M2_kernel_elastic_net` | +0.079 [-0.037, +0.144] | +0.054 [+0.013, +0.097] (0.0065) | +0.302 [+0.191, +0.399] | +0.092 [+0.043, +0.141] (<0.001) | +0.322 [+0.193, +0.422] |
| | `M3_inmf_elastic_net` | +0.061 [-0.058, +0.125] | +0.036 [+0.002, +0.070] (0.0180) | +0.276 [+0.167, +0.368] | +0.066 [+0.022, +0.111] (0.0020) | +0.294 [+0.168, +0.393] |
| **CD23** | `B0_cell_type_ols` | -0.030 [-0.104, +0.009] | — | +0.045 [-0.062, +0.147] | — | +0.044 [-0.062, +0.147] |
| | **`M1_elastic_net`** | **+0.003** [-0.086, +0.061] | +0.033 [+0.001, +0.063] (0.0255) | **+0.164 [+0.060, +0.265]** | **+0.119 [+0.063, +0.161] (<0.001)** | **+0.172 [+0.068, +0.275]** |
| | `M2_kernel_elastic_net` | -0.001 [-0.101, +0.042] | +0.029 [-0.029, +0.076] (0.147) | +0.144 [+0.057, +0.231] | +0.100 [+0.024, +0.168] (0.0050) | +0.160 [+0.070, +0.241] |
| | `M3_inmf_elastic_net` | -0.011 [-0.098, +0.051] | +0.019 [-0.021, +0.054] (0.142) | +0.132 [+0.018, +0.244] | +0.087 [+0.017, +0.143] (0.0080) | +0.145 [+0.038, +0.254] |
| **ICAM1** | `B0_cell_type_ols` | -0.002 [-0.027, +0.014] | — | +0.080 [+0.022, +0.133] | — | +0.095 [+0.031, +0.154] |
| | `M1_elastic_net` | +0.001 [-0.027, +0.020] | +0.003 [-0.003, +0.009] (0.138) | +0.095 [+0.033, +0.152] | +0.015 [-0.000, +0.029] (0.0270) | +0.104 [+0.043, +0.159] |
| | `M3_inmf_elastic_net` | +0.000 [-0.027, +0.019] | +0.003 [-0.002, +0.007] (0.108) | +0.093 [+0.033, +0.149] | +0.013 [+0.003, +0.023] (0.0050) | +0.105 [+0.039, +0.164] |
| **PD-L2** | `B0_cell_type_ols` | -0.015 [-0.033, -0.002] | — | +0.014 [-0.040, +0.064] | — | +0.015 [-0.037, +0.062] |
| | `M1_elastic_net` | -0.015 [-0.033, -0.001] | +0.000 [-0.001, +0.001] (0.372) | +0.016 [-0.038, +0.066] | +0.002 [-0.003, +0.006] (0.245) | +0.013 [-0.039, +0.059] |
| **CD86** | `B0_cell_type_ols` | -0.009 [-0.018, -0.001] | — | +0.016 [-0.019, +0.049] | — | +0.033 [+0.004, +0.063] |
| | `M3_inmf_elastic_net` | -0.006 [-0.016, +0.003] | +0.003 [-0.001, +0.008] (0.068) | +0.035 [-0.006, +0.072] | +0.019 [+0.003, +0.037] (0.0065) | +0.059 [+0.026, +0.092]* |

*\*`M3` `CD86` $\Delta\rho = +0.026$ ($p < 0.001$) is statistically nominal on an 81%-zero target whose $R^2 < 0$ and $r = 0.035$; CD86 remains effectively unpredictable at this sequencing depth.*

![Aim 1 Incremental Gain Forest Plot](figures/fig1_aim1_delta_ci.svg)

---

### Table 3a — Spatial Split Sensitivity & Cis Target-Gene Ablation (`tables/02_aim1_spatial_cite/`)
*Point estimates (`pooled_oof`); block-bootstrap CIs were computed on the primary split only.*

| Evaluation Setting | Min Train–Val Gap | `M1` VCAM1 $R^2$ ($\Delta R^2$, $r$) | `M1` CD23 $R^2$ ($\Delta R^2$, $r$) | `M2` CD23 $\Delta R^2$ | `M3` CD23 $\Delta R^2$ |
|---|---:|---:|---:|---:|---:|
| `fine_2d_300um` (300 µm tiles, 75 µm buf) | 100.0 µm | +0.1521 (+0.0816, 0.397) | +0.0443 (+0.0443, 0.228) | +0.0084 | +0.0167 |
| **`primary_2d_500um` (all genes)** | **158.1 µm** | **+0.0970 (+0.0724, 0.333)** | **+0.0028 (+0.0330, 0.164)** | **+0.0291** | **+0.0195** |
| **`primary_2d_500um` (excl. 5 cis target genes)** | **158.1 µm** | **+0.0972 (+0.0726, 0.333)** | **+0.0026 (+0.0328, 0.163)** | **+0.0292** | **+0.0348** |
| `strips_500um` (500 µm bands, 200 µm buf) | 250.0 µm | +0.1403 (+0.0910, 0.378) | -0.0058 (+0.0557, 0.141) | **-0.0893** | +0.0350 |

---

### Table 3b — Stronger Aim 1 Composition Controls (`tables/04_sanity_checks/aim1_composition_controls.csv` & `aim1_composition_control_deltas.csv`)
*Evaluated on `primary_2d_500um` (`25` blocks, `2,000` paired bootstrap replicates, `log1p_cp10k` ADT). Tests whether `M1`'s gain over deconvolution-based `B0` survives stronger RNA-PC controls and oracle protein-measured lineage-ADT controls.*

| Target | Model / Control | Pooled $R^2$ | Fold-Mean $R^2$ | Pearson $r$ | Spearman $\rho$ | Paired RNA Increment Beyond Control ($\Delta R^2$, $\Delta r$, $p_r$) |
|---|---|---:|---:|---:|---:|---|
| **VCAM1** | `B0_cell_type_ols` | +0.025 | -0.045 | 0.210 | 0.226 | — |
| | `M1_elastic_net` | +0.097 | +0.032 | 0.333 | 0.353 | vs. `B0`: +0.072, +0.123 ($p < 0.001$) |
| | `B0_plus_rna_pc10` | +0.095 | +0.036 | 0.318 | 0.342 | `M1` vs. `B0+PC10`: +0.002, +0.015 ($p = 0.186$) |
| | **`B0_plus_rna_pc20`** | **+0.107** | **+0.050** | **0.334** | **0.355** | `M1` vs. `B0+PC20`: -0.010, -0.001 ($p = 0.558$) |
| | `M1_beyond_rna_pc20` | +0.111 | +0.054 | 0.341 | 0.360 | vs. `B0+PC20`: +0.003, +0.007 ($p = 0.164$) |
| | `B0_lineage_adt_7_no_cd21` (oracle) | +0.371 | +0.300 | 0.610 | 0.621 | vs. `B0`: +0.347, +0.400 ($p < 0.001$) |
| | `B0_lineage_adt_8` (oracle) | +0.625 | +0.577 | 0.791 | 0.803 | `M1` beyond ADT-8: +0.006, +0.004 ($p = 0.0015$) |
| | **`B0_lineage_adt_18` (oracle)** | **+0.701** | **+0.662** | **0.838** | **0.839** | `M1` beyond ADT-18: **+0.003, +0.002** ($p = 0.0015$) |
| **CD23** | `B0_cell_type_ols` | -0.030 | -0.110 | 0.045 | 0.044 | — |
| | `M1_elastic_net` | +0.003 | -0.084 | 0.164 | 0.172 | vs. `B0`: +0.033, +0.119 ($p < 0.001$) |
| | `B0_plus_rna_pc10` | +0.015 | -0.051 | 0.172 | 0.204 | `M1` vs. `B0+PC10`: -0.012, -0.009 ($p = 0.653$) |
| | **`B0_plus_rna_pc20`** | **+0.017** | **-0.049** | **0.179** | **0.211** | `M1` vs. `B0+PC20`: -0.014, -0.015 ($p = 0.725$) |
| | `M1_beyond_rna_pc20` | +0.021 | -0.051 | 0.192 | 0.217 | vs. `B0+PC20`: +0.004, +0.013 ($p = 0.140$) |
| | `B0_lineage_adt_7_no_cd21` (oracle) | +0.087 | -0.027 | 0.312 | 0.317 | vs. `B0`: +0.118, +0.268 ($p < 0.001$) |
| | `B0_lineage_adt_8` (oracle) | +0.169 | +0.057 | 0.418 | 0.437 | `M1` beyond ADT-8: **-0.002, +0.001** ($p = 0.427$) |
| | **`B0_lineage_adt_18` (oracle)** | **+0.365** | **+0.271** | **0.606** | **0.592** | `M1` beyond ADT-18: **+0.009, +0.007** ($p = 0.011$) |
| **ICAM1** | `B0_cell_type_ols` | -0.002 | -0.012 | 0.080 | 0.095 | — |
| | `M1_elastic_net` | +0.001 | -0.008 | 0.095 | 0.104 | vs. `B0`: +0.003, +0.015 ($p = 0.027$) |
| | `B0_plus_rna_pc20` | -0.002 | -0.013 | 0.094 | 0.082 | `M1` beyond `B0+PC20`: +0.001, +0.006 ($p = 0.001$) |
| | **`B0_lineage_adt_18` (oracle)** | **+0.052** | **+0.040** | **0.251** | **0.269** | `M1` beyond ADT-18: **+0.000, +0.001** ($p = 0.184$) |

---

### Table 4 — Aim 2 Zero-Shot External Transfer to Sprox-seq (`tables/03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv` & `tables/04_sanity_checks/`)
*Models frozen on full Spatial-CITE-seq (`2,492` pixels); zero Sprox-seq protein labels used (`unsupervised_rna_aligned`). Values show Spearman $\rho$ [95% spatial block-bootstrap CI] and Pearson $r$. `B0+PC20` (`aim2_stronger_b0_transfer.csv`) and post-hoc single-weight reference correlations (`single_celltype_baselines.csv`) are shown alongside for context.*

| Section (Donor) | Target | `B0` Spearman $\rho$ [95% CI] ($r$) | `M1` Spearman $\rho$ [95% CI] ($r$) | `M1` $\Delta\rho$ vs. B0 ($p$) | `M2` $\rho$ ($r$) | `M3` $\rho$ ($r$) | `B0+PC20` $\rho$ | Single Weight (FDC/GC/NBC)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **A1 (Donor 1)** | **VCAM1** | +0.625 [+0.488, +0.725] (0.486) | +0.611 [+0.462, +0.708] (0.535) | -0.014 (0.731) | **+0.640** (0.530) | +0.623 (0.517) | +0.644 | `GCBC` +0.649 |
| `N = 3,218` | **CD23** | -0.083 [-0.229, +0.069] (0.085) | +0.072 [-0.083, +0.213] (0.214) | +0.155 (<0.001) | +0.070 (0.199) | +0.049 (0.216) | +0.108 | `NBC/MBC` +0.412 |
| | **ICAM1** | +0.315 [+0.084, +0.551] (0.496) | +0.331 [+0.118, +0.545] (0.489) | +0.016 (0.234) | +0.323 (0.501) | **+0.340** (0.500) | +0.242 | `FDC` +0.332 |
| | **PD-L2** | +0.007 [-0.105, +0.117] (0.082) | +0.025 [-0.088, +0.134] (0.129) | +0.017 (0.076) | -0.006 (0.078) | +0.007 (0.082) | -0.004 | — |
| | **CD86** | -0.161 [-0.249, -0.085] (-0.254) | -0.092 [-0.181, -0.009] (-0.183) | +0.069 (<0.001)† | -0.121 (-0.184) | -0.101 (-0.187) | +0.193 | — |
| **B1 (Donor 1)** | **VCAM1** | **+0.710** [+0.572, +0.777] (0.611) | +0.666 [+0.487, +0.755] (0.626) | -0.044 (0.994) | +0.692 (0.631) | +0.683 (0.621) | +0.714 | `GCBC` +0.773 |
| `N = 3,204` | **CD23** | +0.046 [-0.155, +0.267] (0.118) | +0.161 [-0.011, +0.344] (0.209) | +0.115 (<0.001) | +0.143 (0.188) | +0.124 (0.204) | +0.136 | `NBC/MBC` +0.258 |
| | **ICAM1** | +0.541 [+0.370, +0.667] (0.604) | +0.515 [+0.367, +0.631] (0.601) | -0.025 (0.905) | **+0.543** (0.606) | +0.539 (0.605) | +0.301 | `FDC` +0.320 |
| | **PD-L2** | +0.032 [-0.078, +0.123] (0.035) | +0.054 [-0.050, +0.143] (0.067) | +0.022 (0.071) | +0.025 (0.032) | +0.032 (0.035) | +0.085 | — |
| | **CD86** | +0.013 [-0.145, +0.173] (0.015) | +0.029 [-0.105, +0.172] (0.057) | +0.016 (0.189) | +0.017 (0.029) | +0.039 (0.055) | +0.100 | — |
| **D1 (Donor 2)** | **VCAM1** | +0.760 [+0.664, +0.811] (0.598) | +0.789 [+0.698, +0.832] (0.660) | +0.030 (0.0160) | **+0.799** (0.663) | +0.777 (0.627) | +0.807 | `GCBC` +0.732 |
| `N = 2,665` | **CD23** | +0.450 [+0.304, +0.556] (0.400) | +0.453 [+0.326, +0.546] (0.416) | +0.003 (0.413) | **+0.486** (0.428) | +0.455 (0.407) | +0.446 | `GCBC` +0.459 |
| | **ICAM1** | +0.261 [+0.068, +0.450] (0.358) | **+0.316** [+0.145, +0.479] (0.394) | +0.056 (<0.001) | +0.263 (0.358) | +0.301 (0.384) | +0.297 | `FDC` +0.257 |
| | **PD-L2** | +0.116 [-0.044, +0.252] (0.057) | +0.176 [+0.007, +0.319] (0.135) | +0.060 (<0.001) | +0.118 (0.067) | +0.116 (0.057) | +0.257 | — |
| | **CD86** | +0.084 [-0.103, +0.269] (0.141) | +0.153 [-0.038, +0.330] (0.209) | +0.069 (<0.001) | +0.101 (0.162) | +0.157 (0.215) | +0.333 | — |

*\*Best of the three tracked candidate weights (`FDC`, `GCBC`, `NBC/MBC`; post-hoc, not all 14 cell types), so optimistic and—for CD23, where the winner flips from `NBC/MBC` in Donor 1 to `GCBC` in Donor 2—not a fixed predictor; they show that composition carries most of the transferable signal. †CD86 in A1 remains negative for `B0` and `M1–M3` (`-0.161` to `-0.092`), though `B0+PC20` reaches `+0.193` (and `+0.333` in `D1`).*

![Aim 2 Zero-Shot Sprox-seq Transfer](figures/fig2_phase4_sprox_transfer.svg)

---

### Table 5 — Exploratory Canonical Ligand–Receptor PLA Proximity Correlations (`tables/03_aim2_sprox_transfer/phase4_proximity_metrics.csv` & `tables/04_sanity_checks/proximity_pair_share.csv`)
*Exploratory zero-shot Spearman $\rho$ between frozen Spatial-CITE-seq ligand predictions and Sprox-seq PLA pair counts. Each pair is a small share of its ligand's total counts (`0.9–2.9%`, `10.7–12.0%` for `CD23:CD21`), so comparisons are non-circular; measured ligand abundance tracks its pair only moderately (`ρ = 0.23–0.68`), setting an approximate upper bound.*

| Proximity Complex | Pair Share of Ligand Counts | Measured Ligand vs. Pair $\rho$ (`A1`/`B1`/`D1`) | `A1` (`B0` → `M1`, $p$) | `B1` (`B0` → `M1`, $p$) | `D1` (`B0` → `M1`, $p$) |
|---|---:|---:|---:|---:|---:|
| **`VCAM1:ITGA4`** | 2.3–2.8% | 0.40 / 0.37 / 0.38 | +0.203 → +0.250 (0.0020) | +0.208 → +0.216 (0.250) | +0.236 → +0.271 (0.0015) |
| **`CD23:CD21`** | 10.7–12.0% | 0.61 / 0.62 / 0.68 | -0.062 → +0.086 (<0.001) | +0.167 → +0.246 (<0.001) | +0.450 → +0.445 (`M2` +0.470) |
| **`PDL2:CD279`** | 2.6–2.9% | 0.28 / 0.34 / 0.36 | -0.050 → +0.002 (<0.001) | -0.015 → +0.038 (<0.001) | +0.067 → +0.118 (<0.001) |
| **`CD86:CD28`** | 0.9–1.1% | 0.28 / 0.29 / 0.35 | -0.014 → +0.026 (<0.001) | +0.037 → +0.063 (0.0020) | +0.085 → +0.114 (0.0020) |
| **`ICAM1:LFA1`** | 1.3–1.7% | 0.23 / 0.33 / 0.34 | -0.051 → -0.044 (0.345) | +0.129 → +0.116 (`M3` +0.130) | +0.030 → +0.072 (<0.001) |

---

## 4. Visual Spatial Maps & Biological Interpretation

![VCAM1 Spatial Map](figures/fig3_spatial_map_vcam1.svg)

![CD23 Spatial Map](figures/fig4_spatial_map_cd23.svg)

1. **Modest, split-consistent RNA gain over deconvolution `B0` primarily reflects composition re-estimation:** On `VCAM1` and `CD23`, `M1_elastic_net` outperforms deconvolution-based `B0` with similar incremental gains across all three spatial CV splits (`fine_2d_300um`, `primary_2d_500um`, `strips_500um`; primary $\Delta R^2 = +0.072$ and $+0.033$; $\Delta r = +0.123$ and $+0.119$, $p < 0.001$). However, absolute variance explained is small (`VCAM1` pooled $R^2 = 0.097$, fold-mean $0.032$; `CD23` pooled $R^2 = 0.003$, fold-mean $-0.084$, far below the `~0.97` / `~0.91` shot-noise ceilings). Stronger composition controls (Table 3b) sharpen the interpretation: **`B0 + 20 RNA PCs`** matches or exceeds `M1` (`VCAM1` $R^2 = 0.107$, `CD23` $R^2 = 0.017$; fitting 2,000-gene Elastic Net to its residuals adds $\Delta R^2 \le 0.004$, $p > 0.25$), and **same-assay non-target lineage ADTs** (8–18 markers) provide an **upper bound** on composition-explained variance of `62.5–70.1%` on `VCAM1` (`37.1%` without `CD21`) and `16.9–36.5%` on `CD23` (`8.7%` without `CD21`, noting that `CD21` is both an FDC marker and `CD23`'s physical partner and that same-assay ADTs share technical/denominator variation that RNA cannot see). Adding 2,000-gene RNA Elastic Net beyond `ADT-18` yields a tiny, statistically nonzero increment (`VCAM1` $+0.003, p = 0.002$; `CD23` $+0.009, p = 0.015$; `< 1%` variance). Thus, while this does not prove cell-state signal is absent (even `ADT-18` sits ~27 points below `VCAM1`'s ~0.97 ceiling), at `~3.1k` shared UMIs/pixel supervised spatial RNA primarily compensates for noisy reference deconvolution.
2. **Cis-mRNA ablation rules out direct transcript lookup; iNMF programs are descriptive:** Excluding all five target-encoding mRNAs (`PDCD1LG2`, `CD86`, `VCAM1`, `ICAM1`, `FCER2`) leaves `M1` unchanged (`VCAM1` $R^2 = 0.0970 \to 0.0972$; `CD23` $R^2 = 0.0028 \to 0.0026$) because own-mRNA barely tracks own-protein in Spatial-CITE-seq ($\rho \le 0.09$ across all five targets; `tables/04_sanity_checks/cis_mrna_detection.csv`). Shared iNMF factors (`tables/02_aim1_spatial_cite/phase3_inmf_top_genes.csv`, fold 0 only) mix B-cell transcription factors (`POU2F2`, `POU2AF1`, `SPIB`) with ribosomal (`RPL*`, `RPS*`), mitochondrial (`MT-*`), stromal, and housekeeping genes, without pathway enrichment or cross-fold stability testing; they should be interpreted as descriptive tissue-context mixtures rather than validated regulatory pathways.
3. **Linear regularization beats nonlinear RBF kernels under macro-spatial shift; neither `M1` nor `B0+PC20` dominates on Aim 2:** While `M2_kernel_elastic_net` performs competitively on 2D tiles and external `VCAM1`/`CD23`, it degrades sharply on `CD23` during whole-band extrapolation (`strips_500um` $R^2 = -0.151$, $\Delta R^2 = -0.089$), whereas linear `M1` and factor-based `M3` remain above `B0`. On Sprox-seq transfer, neither `M1` nor `B0 + 20 RNA PCs` dominates across all targets: `M1` is stronger on Donor 1 `ICAM1` (`0.515` vs. `0.301` in `B1`), whereas `B0 + 20 RNA PCs` outperforms `M1` on `VCAM1` across all three sections (`0.644–0.807`), `CD86` (`A1` `0.193`, `D1` `0.333` vs. `M1` `-0.092`, `0.153`), and Donor 2 `PD-L2` (`0.257` vs. `0.176`).
4. **Zero-shot cross-platform transfer succeeds on structured ligands and is driven primarily by tissue composition:** Frozen `B0`/`M1–M3` models transfer well for `VCAM1` ($\rho = 0.61\text{–}0.80$; `0.64–0.81` for `B0+PC20`), moderately for `ICAM1` (`0.26–0.54`), and for `CD23` in Donor 2 (`0.45–0.49`). Most of the transferable signal reflects germinal-center and follicle composition: the `GCBC` weight alone ranks `VCAM1` at $\rho = 0.65\text{–}0.77$ (acting as a spatial proxy for FDC networks, since the `FDC` weight itself is poorly estimated and tracks `VCAM1` at `-0.03` to `0.17`). For `CD23`, one of the three tested weights (`FDC`, `GCBC`, `NBC/MBC`) matches or exceeds `M1` in every section, but which weight wins flips by donor (`NBC/MBC` in Donor 1: `0.41` / `0.26`; `GCBC` in Donor 2: `0.46`)—so single weights are not a usable fixed predictor, but demonstrate that composition drives transfer and that `B0` trained on Spatial-CITE-seq learned a CD23-to-composition mapping that does not generalize to Donor 1. A plausible, testable hypothesis for why Sprox-seq correlations exceed within-section Spatial-CITE-seq CV is a single causal chain: larger `55 µm` spots and ~4× deeper RNA (`13–15k` vs. `3.1k` shared UMIs) yield sharper deconvolution and PC estimates, strengthening composition-driven transfer (testable by downsampling Sprox-seq RNA to `~3k` UMIs); similarly, less sparse Sprox-seq `CD86` counts plus broad B-cell/APC-zone RNA PCs are a plausible hypothesis for why `B0+PC20` transfers `CD86` at `0.33` in `D1`. Exploratory PLA proximity correlations (Table 5) track pair counts at or below what follows from ligand abundance and do not independently validate physical ligand–receptor binding.

---

## 5. Limitations & Statistical Considerations

- **Multiplicity:** Across all saved Phase 3–4 tables there are `504` uncorrected one-sided bootstrap $p$-values (`45` Aim 1 primary, `270` Aim 2 transfer across both scaling modes and cross-scale $\Delta R^2$, `189` proximity; excluding cross-scale $\Delta R^2$ and the redundant scaling mode leaves `~90` transfer and `~126` proximity tests). Within the `45`-test Aim 1 family (Bonferroni threshold $0.05 / 45 \approx 0.0011$), eight tests survive: `VCAM1` `M1` ($\Delta R^2, \Delta r, \Delta\rho$) and `M2` ($\Delta r, \Delta\rho$), `CD23` `M1` ($\Delta r, \Delta\rho$), and `CD86` `M3` ($\Delta\rho = +0.026$ on 81% zeros, effectively unpredictable). `CD23` `M1` $\Delta R^2$ ($p = 0.026$) does not survive Bonferroni.
- **Fixed-prediction bootstrap:** Spatial tile resampling holds out-of-fold and frozen predictions fixed, capturing test-set spatial variability but not model-refitting variability. Bootstrap CIs were computed for the primary Aim 1 split only (`fine_2d_300um` and `strips_500um` are point estimates).
- **Effective sample size & single-donor training:** Aim 1 trains and cross-validates on one `2.5 × 2.5 mm` section from one donor. Because the `2,492` pixels are strongly spatially autocorrelated, the effective sample size is roughly the `25` `500 µm` tiles. Generalization across donors rests on Aim 2 (`n = 2` Sprox-seq donors).
- **Pooled vs. fold-averaged $R^2$:** Pooled out-of-fold $R^2$ compares predictions against one global mean and credits between-region shifts, whereas fold-averaged $R^2$ evaluates variance explained within each held-out region (`M1` `VCAM1`: `0.097` pooled vs. `0.032` fold-mean; `CD23`: `0.003` vs. `-0.084`). Both are reported in Table 3b and `phase3_cv_metrics.csv`.
- **Approximate noise ceiling:** The Poisson delta-method ceiling is evaluated on `log1p(raw)` counts and ignores antibody background and nonspecific binding; it should be read only as a rough upper bound.
- **Noisy deconvolution in Spatial-CITE-seq:** As demonstrated by Table 1 and Table 3b, `poisson_mle` RNA weights weakly track lineage proteins in `25 µm` pixels, motivating the oracle lineage-ADT and RNA-PC controls that resolve Aim 1.
