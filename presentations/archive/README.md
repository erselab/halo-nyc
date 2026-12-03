# Archived presentation figures

Superseded on 2026-12-03, when the poster set moved to the M6 error model (`../FIGURE_CAPTIONS.md`, "Poster set"). They are kept for reference; their captions are in the "Earlier figure set" section of `../FIGURE_CAPTIONS.md`.

| files | superseded by | why |
|---|---|---|
| `fig0_inversion_flowchart`, `fig0_inversion_flowchart_poster` | the `_m6` versions | reference-run R and background |
| `fig0_inversion_flowchart_detailed`, `_detailed_v2` | `fig0_inversion_flowchart_detailed_v3` | settings as of §32 and §33–34 |
| `fig1_flux_scale_factors`, `fig2_residual_maps`, `fig3_background_leg_offsets`, `fig5_water_exclusion` | the `_m6` versions | reference error model |
| `fig8_prior_sensitivity`, `nyc_box_sensitivity.csv` | `fig8_prior_sensitivity_m6`, `nyc_box_sensitivity_m6.csv` | reference error model; every row is now under M6 |
| `fig7_prior_inventory_spread`, `prior_inventory_totals_core.csv`, `scripts/make_fig7_prior_inventory_spread.py` | `fig_prior_emission_maps`, `table_prior_inventories` | native inventory files and a different city box; the new ones use the priors as the inversion uses them |
| `table1_tests_summary`, `table1_tests_highlights`, `tests_summary.csv`, `tests_highlights.csv`, `TESTS_TABLE.md`, `TESTS_HIGHLIGHTS.md` | the `_v2` versions | tests through §32 only |

The reference-model figures can still be regenerated: their scripts draw them by default (without `--variant m6`) into `presentations/scripts/output/`. To re-run the archived Fig 7 script, copy it back to `presentations/scripts/` (it imports `_common.py` from there).
