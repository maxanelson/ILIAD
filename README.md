# ILIAD

ILIAD (*Interpretable LIgand Analysis of Datasets*) evaluates how much signaling-ligand surface protein variation can be recovered from spatial RNA beyond cell-type composition in human tonsil, and whether fitted relationships transfer zero-shot across donors and spatial technologies.

- **[Report tables and reproduction guide](report/README.md)** — Scripts, saved values and LaTeX outputs for Tables 4–7 of the final report.
- **[results/FINDINGS_AND_OVERVIEW.md](results/FINDINGS_AND_OVERVIEW.md)** — Full methods, summary tables (including 2,000-replicate spatial block-bootstrap 95% CIs and stronger composition controls), vector SVG figures (`results/figures/`), and biological interpretation across Aim 1 and Aim 2.
- **[PROGRESS.md](PROGRESS.md)** — Chronological technical log of dataset dimensions, gene overlap, deconvolution calibration, spatial splits, and results.

---

## Mathematical Overview

The equations below describe the implemented models. Let $i$ index spots, $g$ genes, $k$ reference cell types, and $p$ target proteins. Each protein is modeled separately on the normalized ADT scale $y_{ip}=\log(1+10^4 c_{ip}/\sum_q c_{iq})$, where $c_{ip}$ is its raw ADT count and the denominator includes the full ADT panel.

### Poisson Deconvolution: Estimating RNA-Mixture Weights

Let $x_{ig}$ be a raw RNA marker count and $R_{gk}$ the fixed, independent reference expression for gene $g$ in cell type $k$. We fit nonnegative contributions $\beta_{ik}$ using an additive Poisson model:

$$
x_{ig}\sim\mathrm{Poisson}(\mu_{ig}),\qquad
\mu_{ig}=\sum_{k=1}^{K}R_{gk}\beta_{ik},\qquad \beta_{ik}\geq 0.
$$

Ignoring terms constant in $\beta$, maximum likelihood minimizes

$$
\widehat{\beta}_i=\underset{\beta_i\geq 0}{\mathrm{arg}\,\min}\;
\sum_g\left[\mu_{ig}-x_{ig}\log\mu_{ig}\right].
$$

The implementation uses 200 multiplicative EM updates, then normalizes the fitted contributions:

$$
\beta_{ik}\leftarrow\beta_{ik}
\frac{\sum_g R_{gk}\,x_{ig}/\mu_{ig}}{\sum_g R_{gk}},\qquad
w_{ik}=\frac{\widehat{\beta}_{ik}}{\sum_{k'}\widehat{\beta}_{ik'}}.
$$

Here $K=14$, and the fit uses 1,500 reference-selected markers with technical genes and all five target-encoding genes excluded. Reference columns are normalized **before** marker subsetting; their retained column sums remain in the update. The $w_{ik}$ sum to one and represent **relative RNA-pool shares**, rather than calibrated cell fractions. A spot with zero marker counts receives uniform fallback weights and is logged.

The update is the fixed-reference form of the generalized-KL multiplicative rule described by [Lee & Seung (2001)](https://proceedings.neurips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html). [Cable et al. (2022; RCTD)](https://doi.org/10.1038/s41587-021-00830-w) provides related spatial count-mixture methodology. ILIAD implements a simpler additive Poisson estimator, without RCTD's platform-effect and additional variability terms.

Implementation: [src/iliad/deconvolution.py](src/iliad/deconvolution.py).

### Composition Baseline and Elastic Net (`B0`, `M1`)

First, ordinary least squares fits the composition baseline without regularization. RNA models then predict its training residuals:

$$
\widehat y_{ip}^{B0}=\widehat a_p+\mathbf w_i^\top\widehat{\mathbf b}_p,\qquad
r_{ip}=y_{ip}-\widehat y_{ip}^{B0}.
$$

For a feature vector $\mathbf z_i$, the residual Elastic Net solves

$$
(\widehat\theta_{0p},\widehat{\boldsymbol\theta}_p)=
\underset{\theta_0,\boldsymbol\theta}{\mathrm{arg}\,\min}\left[
\frac{1}{2n}\sum_{i\in\mathcal T}
\left(r_{ip}-\theta_0-\mathbf z_i^\top\boldsymbol\theta\right)^2
+\alpha\rho\lVert\boldsymbol\theta\rVert_1
+\frac{\alpha(1-\rho)}{2}\lVert\boldsymbol\theta\rVert_2^2
\right].
$$

Here $\mathcal T$ contains the $n$ training spots, $\alpha$ controls penalty strength, and $\rho$ balances sparsity ($L_1$) against coefficient shrinkage ($L_2$). The residual intercept is unpenalized. For `M1`, $\mathbf z_i$ contains 2,000 standardized training-fold highly variable genes (HVGs). Final predictions add the residual model to the baseline:

$$
\widehat y_{ip}=\widehat y_{ip}^{B0}+\widehat\theta_{0p}
+\mathbf z_i^\top\widehat{\boldsymbol\theta}_p.
$$

This gives estimated composition the first opportunity to explain protein variation. Gains measure signal beyond this estimated baseline; stronger composition controls are evaluated separately. Elastic Net follows [Zou & Hastie (2005)](https://doi.org/10.1111/j.1467-9868.2005.00503.x).

Implementation: [baseline.py](src/iliad/models/baseline.py), [elastic_net.py](src/iliad/models/elastic_net.py).

### RBF Kernel Elastic Net (`M2`)

To capture nonlinear relationships, `M2` concatenates standardized mixture weights with 50 standardized RNA principal components into $\mathbf u_i$. The radial basis function (RBF) kernel measures similarity:

$$
k(\mathbf u_i,\mathbf u_j)=\exp\!\left(-\gamma\lVert\mathbf u_i-\mathbf u_j\rVert_2^2\right).
$$

Larger $\gamma$ makes similarity more local. With $d_u$ joint input dimensions, the candidate values are $\gamma\in\lbrace 0.25,1,4\rbrace/d_u$. A [Nyström approximation (Williams & Seeger, 2001)](https://proceedings.neurips.cc/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf) uses 200 training landmarks to produce explicit features $\boldsymbol\phi(\mathbf u_i)$ satisfying $\boldsymbol\phi(\mathbf u_i)^\top\boldsymbol\phi(\mathbf u_j)\approx k(\mathbf u_i,\mathbf u_j)$. Their standardized values replace $\mathbf z_i$ in the same residual Elastic Net above. Thus the nonlinear correction can depend on both RNA state and estimated composition.

Implementation: `KernelElasticNet` in [elastic_net.py](src/iliad/models/elastic_net.py).

### Integrative Nonnegative Matrix Factorization (`M3`)

`M3` groups training spots into $D=5$ composition niches using KMeans on $\mathbf w_i$. For each niche, $X_d\in\mathbb R_{\geq 0}^{n_d\times G}$ contains 1,500 nonnegative `log1p_cp10k` RNA HVGs. Integrative NMF (iNMF) learns shared programs $W$, niche-specific shifts $V_d$, and spot loadings $H_d$:

$$
\min_{W,V_d,H_d\geq 0}\;
\sum_{d=1}^{D}\left\lVert X_d-H_d(W+V_d)\right\rVert_F^2
+\lambda\sum_{d=1}^{D}\left\lVert H_dV_d\right\rVert_F^2.
$$

Here $W,V_d\in\mathbb R_{\geq0}^{F\times G}$ and $H_d\in\mathbb R_{\geq0}^{n_d\times F}$, with $F=20$ factors and $\lambda=5$. The Frobenius norm $\lVert\cdot\rVert_F$ measures reconstruction error across all matrix entries. The second term discourages relying entirely on niche-specific programs, encouraging a shared representation.

After fitting, both training and unseen spots are assigned to a niche and projected onto the frozen programs by penalized nonnegative least squares. Standardized factor loadings replace $\mathbf z_i$ in the residual Elastic Net. iNMF follows [Yang & Michailidis (2016)](https://doi.org/10.1093/bioinformatics/btv544) and its single-cell application in [Welch et al. (2019; LIGER)](https://doi.org/10.1016/j.cell.2019.05.006). ILIAD adapts the grouping to composition niches within a training section and uses its own multiplicative-update implementation.

Implementation: [src/iliad/models/inmf.py](src/iliad/models/inmf.py). Preprocessing and representations are fitted using outer-training spots; penalty and kernel settings are selected by spatially grouped inner CV. For zero-shot transfer, the fitted models are frozen before evaluating Sprox-seq protein labels.

---

## System Requirements & Dependencies

- **Python:** `>= 3.11` (tested on Python `3.11.14`, macOS / Apple Silicon CPU).
- **Hardware:** CPU-only (no GPU required); ~4 GB RAM and ~1–2 GB free disk space for raw archives and intermediate matrices.
- **Compilation:** Pure Python package; no manual compilation step is required.
- **Core dependencies** (pinned in [pyproject.toml](pyproject.toml)):
  - `numpy==2.4.2`, `pandas==3.0.1`, `scipy==1.17.1`, `scikit-learn==1.8.0`, `pyreadr==0.5.9`, `PyYAML==6.0.3`
- **Optional dependencies:**
  - `test`: `pytest==9.1.1`
  - `h5ad`: `anndata==0.12.3` (only needed when supplying a custom `.h5ad` deconvolution reference)

### Installation

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

---

## Public Input Data

Place the following publicly available archives in `data/raw/` (ignored by Git):

| File | Source & Reference | Contents |
|---|---|---|
| `GSE213264_RAW.tar` | [GEO GSE213264](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE213nnn/GSE213264/suppl/GSE213264_RAW.tar) — Liu et al., *Nat. Biotechnol.* (2023) | Spatial-CITE-seq human tonsil paired RNA (`GSM6578062`) and ADT (`GSM6578071`) matrices (`2,492` pixels). |
| `GSE304749_RAW.tar` | [GEO GSE304749](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE304nnn/GSE304749/suppl/GSE304749_RAW.tar) — Wang et al. (2026) | Sprox-seq human tonsil Visium sections `A1` (`GSM9156293`/`GSM9156300`), `B1` (`GSM9156294`/`GSM9156303`, Donor 1), and `D1` (`GSM9156297`/`GSM9156305`, Donor 2). |
| `ref.zip` | [Zenodo 16782547](https://zenodo.org/records/16782547/files/ref.zip?download=1) — Crowell & Pascual-Reguant | Independent human tonsil reference (`mtx.rds`: `37,378` genes × `14` cell-type mean expression profiles). |

`scripts/01_fetch_and_inspect.py --download` can fetch missing GEO archives automatically when network access is available.

---

## Test-Run & Full Pipeline Reproduction

Run all commands from the repository root with the virtual environment activated.

### 1. Run the Unit Test Suite

```sh
python -m unittest discover -s tests -v
# or: pytest -v
```

All 28 unit tests run on self-contained synthetic fixtures (no raw data required) and verify leakage prevention, deconvolution identifiability, spatial buffer geometry, block-bootstrap confidence intervals, and PLA probe remapping.

### 2. Run the analysis pipeline

```sh
python scripts/01_fetch_and_inspect.py
python scripts/02_prepare_splits.py
python scripts/02_harmonize_rna.py
python scripts/03_deconvolve.py
python scripts/03_baseline_cv.py --proportions data/processed/deconvolution/spatial_cite_mixtures.csv
python scripts/04_train_phase3_cv.py
python scripts/05_zero_shot_transfer.py --n-bootstrap 2000
python scripts/06_sanity_checks.py --n-bootstrap 2000 --seed 42
```

To regenerate [`deconvolution_benchmark.csv`](results/tables/01_calibration/deconvolution_benchmark.csv), run the [calibration notebook](notebooks/01_phase2_5_calibration_verification.ipynb) through Section 2 after RNA harmonization. It compares four estimators on simulated mixtures and eight non-target lineage proteins in Spatial-CITE-seq. The script `03_deconvolve.py` applies the selected estimator to all four sections.

The pipeline uses Sprox-seq RNA for gene matching and mixture estimation. It reserves Sprox-seq protein measurements for evaluation in `scripts/05_zero_shot_transfer.py` and `scripts/06_sanity_checks.py`.

---

## Repository Structure & File Reference

### Configuration Files (`configs/`)

- [`configs/datasets.yaml`](configs/datasets.yaml) — GEO accessions, archive names, download URLs, sample IDs, `50 µm` DBiT-seq center-to-center pitch, verified Sprox-seq left-probe swaps (`VCAM1_B -> CD40_A`, `CD29_B -> CD279_A`, `LFA1_B -> CD11a_A`), excluded probe (`HLADPRQ`), and QC thresholds.
- [`configs/deconvolution.yaml`](configs/deconvolution.yaml) — Reference path/format (`rds` or `h5ad`), deconvolution estimator (`poisson_mle`, `nb_mle`, `varw_nnls`, `nnls`), Negative Binomial dispersion (`nb_dispersion: 0.5`), EM iteration cap (`max_iter: 200`), target-encoding gene exclusions (`PDCD1LG2`, `CD86`, `VCAM1`, `ICAM1`, `FCER2`), and reference-only marker selection settings (`max_genes: 1500`, `min_expression: 2e-5`, `min_fold_change_vs_median: 3.0`, `exclude_technical_genes: true`, `preserve_full_clean_scale: true`).
- [`configs/experiments.yaml`](configs/experiments.yaml) — Target transform (`log1p_cp10k`), 5 target ligands and encoding genes, random seed (`42`), inner CV folds (`4`), HVG screening (`n_hvg: 2000`, `min_spots_expressed: 10`), model hyperparameters (`elastic_net`, `kernel_elastic_net`, `inmf`), and paths to the 3 spatial CV split manifests.
- [`configs/ligands.yaml`](configs/ligands.yaml) — Shared transfer ligand panel (`PD-L2`, `CD86`, `VCAM1`, `ICAM1`, `CD23`) with encoding gene symbols and protein aliases.
- [`configs/split_plan.json`](configs/split_plan.json) — Spatial cross-validation design: primary `buffered_2d_spatial_blocks` (`500 µm` tiles, `150 µm` buffer, `5` folds, seed `42`), fine-scale `2d_300um` (`300 µm` tiles, `75 µm` buffer), and `strips_500um` (`500 µm` vertical bands, `200 µm` buffer), plus donor group definitions.

### Pipeline Scripts & CLI Parameters (`scripts/`)

| Script | Purpose | Key CLI Parameters (defaults) |
|---|---|---|
| [`scripts/01_fetch_and_inspect.py`](scripts/01_fetch_and_inspect.py) | Inventory GEO archives, spot counts, feature overlap, and target panel. | `--data-dir` (`data/raw`), `--report` (`data/processed/phase1_qc.json`), `--download` (flag) |
| [`scripts/02_prepare_splits.py`](scripts/02_prepare_splits.py) | Compute Spatial-CITE-seq spot QC, Moran's I, shot-noise ceilings, and 3 spatial CV split manifests. | `--data-dir` (`data/raw`), `--output-dir` (`data/processed`), `--block-size-um`, `--buffer-um`, `--strategy`, `--seed` |
| [`scripts/02_harmonize_rna.py`](scripts/02_harmonize_rna.py) | Harmonize unambiguous shared RNA genes (`17,597` genes) across Spatial-CITE-seq and Sprox-seq `A1`/`B1`/`D1`. | *(reads paths from `configs/datasets.yaml`)* |
| [`scripts/03_deconvolve.py`](scripts/03_deconvolve.py) | Fit reference-based RNA mixture weights for all four sections using the selected estimator. | `--config` (`configs/deconvolution.yaml`), `--output-dir` (`data/processed/deconvolution`), `--method`, `--nb-dispersion` |
| [`scripts/03_baseline_cv.py`](scripts/03_baseline_cv.py) | Evaluate the deconvolution-based `B0` OLS baseline on spatial CV folds. | `--proportions` *(required)*, `--split` (`spatial_cv.json`), `--qc` (`spot_qc.csv`), `--target-transform` (`log1p_cp10k`), `--metrics`, `--predictions` |
| [`scripts/04_train_phase3_cv.py`](scripts/04_train_phase3_cv.py) | Train and cross-validate `B0`, `M1` (Elastic Net), `M2` (Kernel Elastic Net), and `M3` (iNMF + Elastic Net) across all 3 splits plus cis target-gene ablation. | `--config` (`configs/experiments.yaml`) |
| [`scripts/05_zero_shot_transfer.py`](scripts/05_zero_shot_transfer.py) | Fit models on all Spatial-CITE-seq pixels, freeze them, and evaluate transfer and PLA proximity on Sprox-seq `A1`/`B1`/`D1` with spatial block-bootstrap intervals. | `--n-bootstrap` (`2000`) |
| [`scripts/06_sanity_checks.py`](scripts/06_sanity_checks.py) | Run stronger Aim 1 composition controls (`B0 + RNA PCs`, oracle lineage-ADT baselines), Aim 2 `B0 + RNA PCs` transfer, single-weight baselines, cis-mRNA detection, and PLA pair-share diagnostics. | `--n-bootstrap` (`2000`), `--seed` (`42`), `--out-dir` (`results/tables/04_sanity_checks`) |

### Core Library (`src/iliad/`)

- [`src/iliad/io.py`](src/iliad/io.py) — Stream-reads deposited GEO `.tar` archives without full disk extraction.
- [`src/iliad/qc.py`](src/iliad/qc.py) — Spot alignment, feature-label inventory, and candidate transfer panel matching.
- [`src/iliad/prepare.py`](src/iliad/prepare.py) — Paired Spatial-CITE-seq spot QC and shared target matrix preparation.
- [`src/iliad/harmonize.py`](src/iliad/harmonize.py) — Cross-platform gene symbol matching (hyphen/dot normalization with collision exclusion).
- [`src/iliad/reference_io.py`](src/iliad/reference_io.py) — Loaders for independent `rds` and `h5ad` (`single_cell` or `profiles`) cell-type references.
- [`src/iliad/deconvolution.py`](src/iliad/deconvolution.py) — Reference-only marker selection and nonnegative mixture estimators (`poisson_mle`, `nb_mle`, `varw_nnls`, `nnls`).
- [`src/iliad/splits.py`](src/iliad/splits.py) — Spatially buffered 2D-block and contiguous-strip cross-validation generator and validator.
- [`src/iliad/preprocessing.py`](src/iliad/preprocessing.py) — Inside-fold `log1p_cp10k` RNA normalization, variance screening, and standardization (`FoldRNAPreprocessor`).
- [`src/iliad/eval.py`](src/iliad/eval.py) — Out-of-fold evaluation metrics (`R²`, Pearson `r`, Spearman `ρ`, AUROC) and paired spatial block-bootstrap CIs.
- [`src/iliad/transfer.py`](src/iliad/transfer.py) — Zero-shot Sprox-seq PLA protein and canonical ligand–receptor proximity evaluation.
- [`src/iliad/viz.py`](src/iliad/viz.py) — Zero-dependency vector SVG figure generation.
- `src/iliad/models/`:
  - [`base.py`](src/iliad/models/base.py) — Common spot-level prediction model interface.
  - [`baseline.py`](src/iliad/models/baseline.py) — Cell-type composition OLS baseline (`B0`).
  - [`elastic_net.py`](src/iliad/models/elastic_net.py) — Cell-type-controlled Elastic Net (`M1`) and Nyström RBF Kernel Elastic Net (`M2`).
  - [`inmf.py`](src/iliad/models/inmf.py) — Cell-type-aware Integrative NMF followed by supervised Elastic Net (`M3`).

### Tests, Notebooks, Results & Manifests

- `tests/` — 9 unit test modules (`test_inspection.py`, `test_harmonize.py`, `test_reference_io.py`, `test_deconvolution.py`, `test_splits.py`, `test_baseline.py`, `test_evaluation.py`, `test_models_phase3.py`, `test_transfer.py`).
- `notebooks/` — Executed audit notebooks:
  - [`01_phase2_5_calibration_verification.ipynb`](notebooks/01_phase2_5_calibration_verification.ipynb) — Deconvolution benchmark, target `log1p_cp10k` scaling, noise ceilings, and `B0` verification.
  - [`02_phase3_models_and_ablation.ipynb`](notebooks/02_phase3_models_and_ablation.ipynb) — Aim 1 modeling suite (`B0`, `M1`, `M2`, `M3`), 3-split spatial sensitivity, and cis target-gene ablation.
  - [`03_phase4_sprox_transfer.ipynb`](notebooks/03_phase4_sprox_transfer.ipynb) — Reads the saved [Aim 1 bootstrap intervals](results/tables/02_aim1_spatial_cite/phase3_bootstrap_ci.csv) and Aim 2 transfer and proximity results by default, and displays the saved SVG figures.
- `results/` — Tracked summary tables (`results/tables/01_calibration/` through `04_sanity_checks/`), SVG figures (`results/figures/`), [results/README.md](results/README.md), and [results/FINDINGS_AND_OVERVIEW.md](results/FINDINGS_AND_OVERVIEW.md).
- `run_manifests/` — Provenance manifest (`2026-12-09_19-39-58_sanity_checks.json`) recording input SHA-256 prefixes, parameters, package versions, and outputs for the composition-control sanity checks.
- `data/processed/` *(generated locally, gitignored)* — Intermediate QC tables, sparse harmonized RNA matrices (`.npz`), deconvolution mixtures, split manifests, and out-of-fold / zero-shot prediction CSVs.

---

## Methodological Notes

- **Reference configuration:** [configs/deconvolution.yaml](configs/deconvolution.yaml) selects the reference archive, RDS member, estimator, and marker settings. To use an `.h5ad` reference, install `pip install -e '.[h5ad]'`, set `format: h5ad`, and choose `representation: single_cell` (averaging per-cell library-size-normalized counts by `cell_type_column`) or `profiles` (observations = cell types, variables = genes, linear-scale nonnegative mean expression). Fitted weights are normalized to sum to one per spot and represent relative RNA-pool shares rather than calibrated cell counts.
- **Target normalization:** ADT targets are transformed to per-spot `log1p_cp10k` (`log1p(raw / protein_umis * 1e4)`), removing the 25-fold capture-depth confound while preserving exact zeros.
- **Spatial validation:** The 50 × 50 Liu DBiT-seq grid uses `25 µm` channels separated by `25 µm` PDMS walls (`50 µm` center-to-center pitch across `2.5 mm`). Primary 5-fold CV (`spatial_cv.json`) partitions `500 × 500 µm` tiles with a `150 µm` Euclidean buffer (`158 µm` minimum train–validation gap), complemented by `300 µm` tiles (`75 µm` buffer) and `500 µm` vertical strips (`200 µm` buffer). All feature screening, PCA, factorization, and inner-CV hyperparameter tuning run strictly inside training folds.
- **Sprox-seq probe annotation:** Inspection of `GSE304749_RAW.tar` confirmed that `A1`, `B1`, and `D1` share the identical left-probe `_B` swap signature (`VCAM1_B`, `CD29_B`, `LFA1_B`). [Sprox-seq data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE304749) · [A1 analysis](https://github.com/jjxia955/Spatial-Prox-seq/blob/main/paper_code/A1_annotation.ipynb)

---

## Method References

- **Multiplicative count-model updates:** Lee, D. D. & Seung, H. S. (2001). [Algorithms for Non-negative Matrix Factorization](https://proceedings.neurips.cc/paper/2000/hash/f9d1152547c0bde01830b7e8bd60024c-Abstract.html). *Advances in Neural Information Processing Systems 13*, 556–562 (NIPS 2000).
- **Related spatial deconvolution:** Cable, D. M. et al. (2022). [Robust decomposition of cell type mixtures in spatial transcriptomics](https://doi.org/10.1038/s41587-021-00830-w). *Nature Biotechnology* **40**, 517–526.
- **Elastic Net:** Zou, H. & Hastie, T. (2005). [Regularization and variable selection via the elastic net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *Journal of the Royal Statistical Society: Series B* **67**, 301–320.
- **Nyström approximation:** Williams, C. K. I. & Seeger, M. (2001). [Using the Nyström Method to Speed Up Kernel Machines](https://proceedings.neurips.cc/paper/2000/file/19de10adbaa1b2ee13f77f679fa1483a-Paper.pdf). *Advances in Neural Information Processing Systems 13*, 682–688 (NIPS 2000).
- **Original iNMF method:** Yang, Z. & Michailidis, G. (2016). [A non-negative matrix factorization method for detecting modules in heterogeneous omics multi-modal data](https://doi.org/10.1093/bioinformatics/btv544). *Bioinformatics* **32**, 1–8.
- **LIGER / single-cell iNMF:** Welch, J. D. et al. (2019). [Single-Cell Multi-omic Integration Compares and Contrasts Features of Brain Cell Identity](https://doi.org/10.1016/j.cell.2019.05.006). *Cell* **177**, 1873–1887.e17.

---

## License

Code is released under the [MIT License](LICENSE). Public datasets retain their respective source terms.
