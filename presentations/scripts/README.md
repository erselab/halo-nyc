# Scripts for the presentation figures

These scripts regenerate the poster set in `presentations/` (captions in `../FIGURE_CAPTIONS.md`). Run them from anywhere:

```bash
cd presentations/scripts
python make_all.py                      # poster set -> presentations/scripts/output/
python make_fig8_prior_sensitivity.py   # one figure
python make_all.py --outdir ../         # write over the committed copies in presentations/
```

The default output folder is `presentations/scripts/output/` (add `presentations/scripts/output/` to `.gitignore`), so a run never overwrites the committed figures unless you pass `--outdir`. Each figure is written as a 300-dpi PNG and a vector PDF. Table 2 (`table2_error_models`) is written by `bayes_opt/scripts/make_error_model_table.py`.

## Error-model variant

Every result-dependent figure shows the **best-fitting error model** by default (variant `ct`; `bayes_opt/RESIDUAL_INVESTIGATION.md` §38.4): a continuous error in flight time (white noise + exponential-in-time term + 40 km mismatch; plane-only background, no per-flight offset), from `bayes_opt/figures/ct/`. Refresh with `cd bayes_opt && sbatch scripts/run_ct_exports.sh` (runs `export_ct_results.py` and the tower scoring) and `python scripts/time_error_sectors.py`. Outputs carry no suffix.

`--variant m6` redraws them for M6 (white noise + per-leg offsets + 40 km mismatch; `bayes_opt/figures/m6/`, from `export_m6_results.py` and `m6_prior_sensitivity.py`); outputs get an `_m6` suffix, and the committed copies are in `../archive/m6/`.

`--variant reference` redraws Figs 0–3, 5 and 8 for the original reference run (10 ppb noise + 25 ppb mismatch at 1.5 km). Those outputs get a `_reference` suffix, and `make_all.py --variant reference` runs only those scripts. The committed reference copies are in `../archive/`.

## Environment

Python ≥ 3.9 with numpy, pandas, matplotlib, netCDF4, h5py, cartopy and shapely. The scripts were tested with Python 3.11.18, numpy 2.4.6, pandas 3.1.2, matplotlib 3.11.2, h5py 3.16.0, cartopy 0.26.0 and shapely 2.2.0.

```bash
conda create -n halo-figs -c conda-forge python=3.11 numpy pandas matplotlib netcdf4 h5py cartopy shapely
```

The map figures (2, 5, 6 and the prior maps) need cartopy and shapely.

## Environment variables

| variable | effect |
|---|---|
| `HALO_NYC_ROOT` | repository root (default: two folders above this one) |
| `NATURAL_EARTH_DIR` | where cartopy looks for, or downloads, the Natural Earth 1:10m layers (default: cartopy's own cache). The first map run downloads four layers (land, ocean, coastline, state lines; about 55 MB unpacked). |

## Poster set: scripts, outputs and inputs

| script | outputs | inputs |
|---|---|---|
| `make_fig0_flowcharts.py` | `fig0_inversion_flowchart_poster` (true size 36 × 12.7 in), `fig0_inversion_configurations` (where each term lives in each configuration) | settings from `halo_oe` (see `INVERSION_METHODS.md`); the matrix reads `bayes_opt/figures/{m6,background_sensitivity,exclude_legs}/` CSVs |
| `make_fig_prior_maps.py` | `fig_prior_emission_maps` | `bayes_opt/runs/inv_{edgar,epa,m3t}_6flight/fields.nc` (priors as used); `m6/priors_m6.csv` |
| `make_table_prior_inventories.py` | `table_prior_inventories`, `prior_inventory_table.csv` | `bayes_opt/figures/m6/prior_inventory_totals_th.csv` |
| `make_fig1_flux_scale_factors.py` | `fig1_flux_scale_factors` | `m6/scale_factors_time.csv` (best-fitting continuous-time model; `bayes_opt/scripts/time_error_sectors.py`), `m6/scale_factors_m6.csv`; single-flight ranges from §19 |
| `make_fig2_residual_maps.py` | `fig2_residual_maps` | `m6/receptors_m6.csv`; Natural Earth |
| `make_fig3_background_leg_offsets.py` | `fig3_background_leg_offsets` | `m6/receptors_m6.csv` (fixed + jointly fitted leg offsets); constants from §28.3, §23 |
| `make_fig_sigma_fit.py` | `fig_sigma_fit` | `m6/sigma_likelihood_profiles.csv` (`bayes_opt/scripts/sigma_likelihood_profiles.py`) |
| `make_fig8_prior_sensitivity.py` | `fig8_prior_sensitivity`, `nyc_box_sensitivity.csv` | `m6/prior_sensitivity_m6.csv` (`bayes_opt/scripts/m6_prior_sensitivity.py`) |
| `make_fig9_tower_evaluation.py` | `fig9_tower_evaluation` | `bayes_opt/figures/tower_evaluation/{hourly,scores_background_variants}.csv`, `m6/partition_m6.csv`, `exclude_legs/aggregate_information_inv_m3t_6flight.csv` (§37; NYC towers Jul–Aug 2023) |
| `make_fig10_synthesis.py` | `fig10_synthesis` | `m6/{priors,partition,robust,offset_sigma}_m6.csv`, `background_sensitivity/{variants,nyc_box_by_error_model,no_broad_terms,leg_time_correlation}.csv` |
| `make_fig_conclusions.py` | `fig_conclusions` (NYC-box sectors: M3T prior, posterior, EDGAR and EPA) | `ct/prior_sensitivity_ct.csv` (`bayes_opt/scripts/export_ct_results.py priors`) |

`_common.py` holds the shared items: paths, flight colours and labels, the default variant, the style settings (font-size ladder, 300-dpi tight save, embedded TrueType fonts) and the basemap helper.

## Documents as PDF

`bash make_doc_pdfs.sh` converts the Markdown documents (the six in `presentations/` and `bayes_opt/RESIDUAL_INVESTIGATION.md`) to `presentations/pdf/`, with the equations typeset. It needs pandoc (conda env `docs`: `mamba create -n docs -c conda-forge pandoc`) and TeX Live (`module load texlive/2026`); it uses lualatex with DejaVu fonts. Re-run it after editing any of those documents.

## Supporting scripts (outputs archived)

These still run individually; their committed outputs are in `../archive/`.

| script | outputs |
|---|---|
| `make_fig4_transport_sensitivity.py` | `fig4_transport_sensitivity` (constants from §15, §18, §20, §30.3) |
| `make_fig5_water_exclusion.py` | `fig5_water_exclusion` (receptor CSVs; Natural Earth; §28.4, §32.3) |
| `make_fig6_point_sources.py` | `fig6_point_sources` (`bayes_opt/figures/emissions_point_source_audit_landfill.csv`; §9, §16, §21) |
| `make_table1.py` | `table1_tests_summary_v2`, `table1_tests_highlights_v2` (reads `../archive/tests_*_v2.csv`) |

## Things to know

- **Hard-coded numbers.** Figs 1, 3, 4 and 6, and part of 5, use values transcribed from tables in `RESIDUAL_INVESTIGATION.md`, because no CSV holds them. Each one is a named constant at the top of its script, with the § it comes from. If a section is revised, update the constant.
- **Known stale label in Fig 6.** The open-circle legend entry ("residual cluster with ~zero prior mass") follows §9. §33.1 later showed that these clusters sit over 0.2–19× the median prior density. Change `CLUSTER_LABEL` to update it.
- **Null geometries.** Some Natural Earth caches / pyshp versions return records with no geometry; `ne_layers` skips them (no effect on the drawn layers).
- **Name check (2026-12-03).** `make_all.py` reproduces exactly the file names in `presentations/` (Table 2 comes from `bayes_opt/scripts/make_error_model_table.py`).
