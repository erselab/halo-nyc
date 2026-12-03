# Scripts for the presentation figures

These scripts regenerate every figure and table in `presentations/`. Run them from anywhere:

```bash
cd presentations/scripts
python make_all.py                      # everything -> presentations/scripts/output/
python make_fig8_prior_sensitivity.py   # one figure
python make_all.py --outdir ../         # write over the committed copies in presentations/
```

The default output folder is `presentations/scripts/output/` (add `presentations/scripts/output/` to `.gitignore`), so a run never overwrites the committed figures unless you pass `--outdir`. Each figure is written as a 300-dpi PNG and a vector PDF.

## M6 variant (`--variant m6`)

The result-dependent figures (1, 2, 3, 5, 8) can be redrawn for the recommended **M6** observation-error model (`bayes_opt/RESIDUAL_INVESTIGATION.md` §35.2: measurement noise + jointly solved per-leg offsets + 40 km along-track mismatch, prior-covariance scale α = 1):

```bash
cd bayes_opt && python scripts/export_m6_results.py      # exact re-solve from the control's saved factors -> bayes_opt/figures/m6/
cd ../presentations/scripts
python make_all.py --variant m6                          # figs 1, 2, 3, 5, 8 -> output/*_m6.png/.pdf
python make_all.py --variant m6 --outdir ../             # or next to the committed reference figures
```

Outputs get an `_m6` suffix, so the reference figures are never overwritten. What changes per figure:

| figure | under `--variant m6` |
|---|---|
| 1 | (a) joint scale factors are M6; (b) reference R vs M6 vs M6 with water-affected footprints excluded. Single-flight ranges stay those of the reference R (§19). |
| 2 | M6 posterior residuals |
| 3 | (a) leg offsets = fixed background offsets + M6 jointly fitted offsets; (b), (c) unchanged (reference analyses §28.3, §23) |
| 5 | M6 residuals in (a)/(b); (d) re-solved under M6 with and without > 20% water footprints; (c) unchanged (§28.4) |
| 8 | adds an "Observation-error model" group (M0, M1, M6 with α = 1); writes `nyc_box_sensitivity_m6.csv` |

Figures 0, 4, 6, 7 and Table 1 do not depend on the error model and are skipped by `make_all.py --variant m6`.

## Environment

Python ≥ 3.9 with numpy, pandas, matplotlib, h5py, cartopy and shapely. The scripts were tested with Python 3.11.18, numpy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, h5py 3.16.0, cartopy 0.26.0 and shapely 2.2.0.

```bash
conda create -n halo-figs -c conda-forge python=3.11 numpy pandas matplotlib h5py cartopy shapely
```

Only Figs 2, 5 and 6 (maps) need cartopy and shapely. Only Fig 7 needs h5py.

## Environment variables

| variable | effect |
|---|---|
| `HALO_NYC_ROOT` | repository root (default: two folders above this one) |
| `NATURAL_EARTH_DIR` | where cartopy looks for, or downloads, the Natural Earth 1:10m layers (default: cartopy's own cache). The first map run downloads four layers (land, ocean, coastline, state lines; about 55 MB unpacked). |

## Scripts, outputs and inputs

| script | outputs | inputs |
|---|---|---|
| `make_fig0_flowcharts.py` | `fig0_inversion_flowchart` (slide), `_poster` (true size 36 × 12.7 in), `_detailed`, `_detailed_v2`, `_detailed_v3` (M6 and ablation), `fig0_inversion_configurations` (where each term lives in each configuration); `--variant m6` gives `_m6` slide and poster flows | settings from `halo_oe` and the reference config (see `INVERSION_METHODS.md`); the configuration matrix reads `bayes_opt/figures/{m6,background_sensitivity,exclude_legs}/` CSVs |
| `make_fig1_flux_scale_factors.py` | `fig1_flux_scale_factors` | constants from RESIDUAL_INVESTIGATION.md §19, §32.2 |
| `make_fig2_residual_maps.py` | `fig2_residual_maps` | `bayes_opt/figures/footprint_land_water_fractions.csv`; Natural Earth |
| `make_fig3_background_leg_offsets.py` | `fig3_background_leg_offsets` | receptor CSV (leg offsets); constants from §28.3, §23 |
| `make_fig4_transport_sensitivity.py` | `fig4_transport_sensitivity` | constants from §15, §18, §20, §30.3 |
| `make_fig5_water_exclusion.py` | `fig5_water_exclusion` | receptor CSV; Natural Earth; constants from §28.4, §32.3 |
| `make_fig6_point_sources.py` | `fig6_point_sources` | `bayes_opt/figures/emissions_point_source_audit_landfill.csv`; receptor CSV; Natural Earth; constants from §9, §16, §21 |
| `make_fig7_prior_inventory_spread.py` | `fig7_prior_inventory_spread`, `prior_inventory_totals_core.csv` | `nyc_ch4_emissions.h5`; M3T prior totals from bundle `tune_0.03ppm_5km` (constant) |
| `make_fig8_prior_sensitivity.py` | `fig8_prior_sensitivity`, `nyc_box_sensitivity.csv` | `bayes_opt/figures/{inventory_comparison,prior_correlation,exclude_legs}/` CSVs (§33–34); `--variant m6`: every row under M6 from `m6/prior_sensitivity_m6.csv` (`scripts/m6_prior_sensitivity.py`) |
| `make_fig9_tower_evaluation.py` | `fig9_tower_evaluation` | `bayes_opt/figures/tower_evaluation/{hourly,scores_background_variants}.csv`, `m6/partition_m6.csv`, `exclude_legs/aggregate_information_inv_m3t_6flight.csv` (§37; NYC towers Jul–Aug 2023) |
| `make_fig10_synthesis.py` | `fig10_synthesis` | `bayes_opt/figures/m6/{priors,partition,robust,offset_sigma}_m6.csv`, `background_sensitivity/{variants,nyc_box_by_error_model,no_broad_terms,leg_time_correlation}.csv` (scorecard by error source; NYC box under each modelling assumption) |
| `make_fig_prior_maps.py` | `fig_prior_emission_maps` | `bayes_opt/runs/inv_{edgar,epa,m3t}_6flight/fields.nc` (priors as used); `m6/priors_m6.csv` |
| `make_table_prior_inventories.py` | `table_prior_inventories`, `prior_inventory_table.csv` | `bayes_opt/figures/m6/prior_inventory_totals_th.csv` (prior NYC-box and core sector totals, t/h and Gg/yr) |
| `make_table1.py` | `table1_tests_summary[_v2]`, `table1_tests_highlights[_v2]` (v2 rows through §35) | `presentations/tests_summary[_v2].csv`, `tests_highlights[_v2].csv` |

`_common.py` holds the shared items: paths, flight colours and labels, the style settings (font-size ladder, 300-dpi tight save, embedded TrueType fonts) and the basemap helper.

## Things to know

- **Hard-coded numbers.** Figs 1, 3, 4 and 6, and parts of 5 and 7, use values transcribed from tables in `RESIDUAL_INVESTIGATION.md`, because no CSV holds them. Each one is a named constant at the top of its script, with the § it comes from. If a section is revised, update the constant.
- **Tables are data-driven.** Edit a row in the `tests_*.csv` file and re-run `make_table1.py`. The Markdown versions (`TESTS_TABLE*.md`, `TESTS_HIGHLIGHTS*.md`) are maintained by hand.
- **Known stale label in Fig 6.** The open-circle legend entry ("residual cluster with ~zero prior mass") follows §9. §33.1 later showed that these clusters sit over 0.2–19× the median prior density. The script keeps the committed wording; change `CLUSTER_LABEL` to update it.
- **Null geometries.** Some Natural Earth caches / pyshp versions return records with no geometry; `ne_layers` skips them (no effect on the drawn layers).
- **Reproducibility check (2026-12-02).** The regenerated PNGs match the committed ones in pixel dimensions and pixel content, except as follows. `table1_tests_summary` differs only in sub-pixel anti-aliasing of the § labels. The three `_v2` files gain a ~0.1 in margin, because the committed copies were saved without a tight bounding box. Both CSVs agree to 0.01.
