# ILIAD

ILIAD (*Interpretable LIgand Analysis of Datasets*) evaluates how much signaling-ligand surface protein variation can be recovered from spatial RNA beyond cell-type composition in human tonsil, and whether fitted relationships transfer zero-shot across donors and spatial technologies.

- **[results/FINDINGS_AND_OVERVIEW.md](results/FINDINGS_AND_OVERVIEW.md)** — Full methods, summary tables (including 2,000-replicate spatial block-bootstrap 95% CIs and stronger composition controls), vector SVG figures (`results/figures/`), and biological interpretation across Aim 1 and Aim 2.
- **[PROGRESS.md](PROGRESS.md)** — Chronological technical log of dataset dimensions, gene overlap, deconvolution calibration, spatial splits, and results.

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

### 2. Reproduce All Results End-to-End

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

Deconvolution and Aim 1 scripts use only Spatial-CITE-seq training data and RNA; Sprox-seq protein labels are reserved strictly for zero-shot evaluation in `scripts/05_zero_shot_transfer.py` and `scripts/06_sanity_checks.py`.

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
| [`scripts/03_deconvolve.py`](scripts/03_deconvolve.py) | Benchmark deconvolution estimators and fit reference-based RNA mixture weights for all 4 sections. | `--config` (`configs/deconvolution.yaml`), `--output-dir` (`data/processed/deconvolution`), `--method`, `--nb-dispersion` |
| [`scripts/03_baseline_cv.py`](scripts/03_baseline_cv.py) | Evaluate the deconvolution-based `B0` OLS baseline on spatial CV folds. | `--proportions` *(required)*, `--split` (`spatial_cv.json`), `--qc` (`spot_qc.csv`), `--target-transform` (`log1p_cp10k`), `--metrics`, `--predictions` |
| [`scripts/04_train_phase3_cv.py`](scripts/04_train_phase3_cv.py) | Train and cross-validate `B0`, `M1` (Elastic Net), `M2` (Kernel Elastic Net), and `M3` (iNMF + Elastic Net) across all 3 splits plus cis target-gene ablation. | `--config` (`configs/experiments.yaml`) |
| [`scripts/05_zero_shot_transfer.py`](scripts/05_zero_shot_transfer.py) | Compute Aim 1 spatial block-bootstrap 95% CIs, fit frozen Aim 1 models on full Spatial-CITE-seq, evaluate zero-shot transfer and PLA proximity on Sprox-seq `A1`/`B1`/`D1`, and render SVG figures. | `--n-bootstrap` (`2000`) |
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
  - [`03_phase4_sprox_transfer.ipynb`](notebooks/03_phase4_sprox_transfer.ipynb) — Spatial block-bootstrap 95% CIs, Aim 2 zero-shot Sprox-seq transfer, canonical PLA proximity correlations, and rendered figures.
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

## License

Code is released under the [MIT License](LICENSE). Public datasets retain their respective source terms.
