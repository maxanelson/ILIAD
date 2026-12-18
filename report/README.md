# Reproducing the report tables

Table numbers refer to the December 18 report. Run the commands below from the repository root. The original analysis used commit `a84db92`. This folder adds the scripts and saved results used to prepare the manuscript.

| Table | Where the numbers come from |
|---|---|
| 4. Regional and within-tile improvement | [check_controls.py](check_controls.py) writes the model estimates and paired intervals to [control_checks.csv](checks/control_checks.csv). [additional_checks.py](additional_checks.py) writes the variance rows to [spatial_scale.csv](checks/spatial_scale.csv). |
| 5. Control models | [06_sanity_checks.py](../scripts/06_sanity_checks.py) writes the [control scores](../results/tables/04_sanity_checks/aim1_composition_controls.csv) and [paired differences](../results/tables/04_sanity_checks/aim1_composition_control_deltas.csv). For the final row, see model `ADT18_without_targets_in_total` in [control_checks.csv](checks/control_checks.csv). |
| 6. Frozen transfer | [05_zero_shot_transfer.py](../scripts/05_zero_shot_transfer.py) supplies the B0 and M1–M3 rows from [transfer metrics](../results/tables/03_aim2_sprox_transfer/phase4_zero_shot_metrics.csv) with `scaling_mode=train_frozen`. [additional_checks.py](additional_checks.py) supplies the 20-PC rows from [fixed_scale_controls.csv](checks/fixed_scale_controls.csv). |
| 7. Paired transfer differences | For M1 minus B0, use the frozen M1 rows in the same transfer metrics file. For M1 minus the 20-PC control, use comparator `B0_plus_rna_pc20` and columns `m1_minus`, `low` and `high` in the fixed-scale controls file. |

### Inspect the submitted values

Tables 4 and 5 were typeset from the CSVs above. With pandas installed, this command rebuilds the LaTeX for Tables 6 and 7 directly from the saved results. It also rebuilds the supplementary aligned-transfer and proximity tables.

```sh
python report/transfer_tables.py
```

The generated files are [transfer_fixed.tex](transfer_fixed.tex), [differences.tex](differences.tex), [transfer_aligned.tex](transfer_aligned.tex) and [proximity.tex](proximity.tex).

### Recompute from the data

Follow the [repository setup, public input archive links and pipeline commands](../README.md). Run the numbered pipeline scripts through 06 to create the harmonized matrices, mixture weights, folds and pixel predictions under `data/processed/`. Then run these commands in the same Python environment.

```sh
python report/check_controls.py
python report/additional_checks.py
python report/transfer_tables.py
```

[verify_report.py](verify_report.py) independently checks the primary bootstrap results and aligned transfer scores against saved predictions. [verify_transfer.py](verify_transfer.py) refits the four frozen models and checks their correlations against the archived results. Both run from the repository root. [make_figures.py](make_figures.py) regenerates the two Results figures with `python report/make_figures.py --repo .` and requires Matplotlib. The [archived run manifest](run_manifests/2026-12-15_00-03-42_additional_checks.json) records input hashes, package versions and seeds for the additional checks.
