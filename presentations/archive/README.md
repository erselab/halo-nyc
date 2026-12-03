# Archived presentation figures

`m6/` holds the poster set as it was under the M6 error model (white noise + per-leg offsets + 40 km mismatch; NYC box 84.5 ± 8.2), archived on 2026-12-03 when the poster moved to the best-fitting continuous-time error model. Regenerate with `--variant m6` (outputs get an `_m6` suffix).

Moved here on 2026-12-03, when `presentations/` became the poster set under the M6 error model (`../FIGURE_CAPTIONS.md`, "Poster set"). Captions for the earlier figures are in the "Earlier figure set" section of `../FIGURE_CAPTIONS.md`.

| files | replaced by / status | why |
|---|---|---|
| `fig0_inversion_flowchart_reference`, `fig0_inversion_flowchart_poster_reference` | `../fig0_inversion_flowchart_poster` | reference-run R and background |
| `fig0_inversion_flowchart_detailed_reference`, `fig0_inversion_flowchart_detailed_v2_reference`, `fig0_inversion_flowchart_detailed_v3` | not in the poster set | multi-column flowcharts (§32, §33–34, M6) |
| `fig0_inversion_flowchart_m6` | `../fig0_inversion_flowchart_poster` | slide-size M6 flow |
| `fig1_flux_scale_factors_reference`, `fig2_residual_maps_reference`, `fig3_background_leg_offsets_reference` | the poster versions in `../` | reference error model |
| `fig8_prior_sensitivity_reference`, `nyc_box_sensitivity_reference.csv` | `../fig8_prior_sensitivity`, `../nyc_box_sensitivity.csv` | reference error model; every row is now under M6 |
| `fig5_water_exclusion_reference`, `fig5_water_exclusion_m6` | supporting, not in the poster set | water-affected footprints (§32) |
| `fig4_transport_sensitivity`, `fig6_point_sources` | supporting, not in the poster set | transport tests and point sources (§9–§30) |
| `fig7_prior_inventory_spread`, `prior_inventory_totals_core.csv`, `scripts/make_fig7_prior_inventory_spread.py` | `../fig_prior_emission_maps`, `../table_prior_inventories` | native inventory files and a different city box |
| `table1_tests_summary`, `table1_tests_highlights`, `tests_summary.csv`, `tests_highlights.csv`, `TESTS_TABLE.md`, `TESTS_HIGHLIGHTS.md` | the `_v2` versions | tests through §32 only |
| `table1_tests_summary_v2`, `table1_tests_highlights_v2`, `tests_summary_v2.csv`, `tests_highlights_v2.csv`, `TESTS_TABLE_v2.md`, `TESTS_HIGHLIGHTS_v2.md` | covered by `../fig10_synthesis` (scorecard) | tests through §35 |

Regenerating: the scripts in `../scripts/` still draw the reference versions with `--variant reference` (suffix `_reference`) and the supporting figures individually (see `../scripts/README.md`). To re-run the Fig 7 script, copy it back to `../scripts/` (it imports `_common.py` from there).
