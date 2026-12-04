# HALO–STAQS NYC CH₄ inversion — figure set (captions and data provenance)

All figures were drawn from data and from numbers already recorded in `halo-nyc`. No inversion was re-run for these figures; Fig. 8 and the v2 tables use inversion outputs already saved in `bayes_opt/figures/` (RESIDUAL_INVESTIGATION.md §33–34).
- **CSV** = `bayes_opt/figures/footprint_land_water_fractions.csv` (8,078 receptors), exported from the `runs/legtest_legoffset_6flight` bundle. Its per-flight n and RMS reproduce the baseline row of RESIDUAL_INVESTIGATION.md §32.3 exactly.
- **§n** = section of `bayes_opt/RESIDUAL_INVESTIGATION.md` (status 2026-08-31) whose table supplies the values.

Flight colours are the same in every figure.

## Poster set (best-fitting error model; 2026-12-03)

All results use the **best-fitting observation-error model**: a continuous error in flight time. The background is a lower-envelope plane per flight, there is no per-flight offset, and R = 2.5 ppb white noise + 38 ppb error wandering in flight time (exponential, τ ≈ 9 min) + 14 ppb mismatch correlated over 40 km. It fits the data better than the leg-offset model M6 (+1,633 log-likelihood units on the same data; `M6_ERROR_MODEL.md` §3; RESIDUAL_INVESTIGATION.md §38.4). Results are exact re-solves from the control inversion's saved factors (`bayes_opt/scripts/export_ct_results.py`): M3T prior, six flights, 8,078 receptors. The NYC box is 40.4–41.1 °N, 74.3–73.5 °W and the core domain 39.9–42.1 °N, 76.9–72.5 °W. **Headline: NYC-box CH₄ emissions 89.2 ± 7.7 Gg yr⁻¹** (M3T prior 149; 84.5 ± 8.2 with M6). The M6 versions of these figures are in `archive/m6/`.

### Method — fig0_inversion_flowchart_poster (optional: fig0_inversion_configurations)
The inversion in five steps. **Orange: fitted first, then held fixed.** (1) The background is a lower-envelope plane per flight, fitted to the 50% of receptors least sensitive to the core domain. (2) Enhancements z = XCH₄ − background. **Blue: solved jointly.** (4) Per-cell emission scale factors for four sectors and buffer emissions outside the core. **Light blue: error covariance, σ's fitted by likelihood.** (3) R = 2.5 ppb measurement noise + 38 ppb error wandering in flight time (τ ≈ 9 min) + 14 ppb mismatch correlated over 40 km.
`fig0_inversion_configurations` shows where each term lives (fixed background, state vector, R, or absent) for the reference run, M6, simplified M6, time-correlated legs, the continuous-time error (recommended) and no leg-scale terms, with each configuration's NYC box and fit.

### Priors — fig_prior_emission_maps and table_prior_inventories
Total CH₄ flux of the three priors as the inversion uses them, regridded to its grid and time-invariant: EDGAR (2022), EPA gridded (2020) and M3T (Pitt et al., 2024). One colour scale, 0–0.2 µmol m⁻² s⁻¹. Blue: inversion core domain; dashed: NYC box. The table gives each prior's NYC-box and core totals by sector in t h⁻¹ (Gg yr⁻¹ in brackets). NYC box: EPA 7.5 (66), EDGAR 8.4 (74), M3T 17.0 (149).

### Fluxes — fig1_flux_scale_factors
(a) Posterior/prior scale factors by sector for the six-flight joint inversion: natural gas 0.88, landfill 0.88, wastewater 0.48, other 1.00, core total 0.88 (core 619 → 545 ± 17 Gg yr⁻¹; NYC box 89.2 ± 7.7). Grey bars: range of single-flight inversions (reference error model, §19); green ticks: 9 Aug alone. (b) The same scale factors under the reference error model, M6, and the continuous-time model. M6 and the continuous-time model agree within 0.04 in every sector, so the sector split does not depend on how the leg-scale error is modelled. "Other" cannot move because its independent per-cell prior errors average out over ~119,000 cells.

### Residuals — fig2_residual_maps
**Whitened innovations** w = G^(−1/2) d, at every receptor, in σ units, with G = H Sₐ Hᵀ + R. If the prior, the Jacobian and the error model are all right, w is independent N(0, 1): no spatial or along-track structure and unit variance. Any banding or gradients would be structure the model fails to explain. The symmetric square root makes w independent of receptor order (`export_ct_results.py whiten`).
- **All flights:** variance 1.00, along-track lag-1 autocorrelation +0.005, excess kurtosis +3.2, 1.0% of receptors beyond 3σ. Under M6: 1.00, **+0.36**, +3.5, 1.4%.
- **What it shows:** the continuous-time model removes the along-track correlation that M6 leaves, and the maps look like noise.
- **What remains:** heavy tails, with a few sharp single-receptor spikes, most on 26 Jul #2 and 28 Jul #2. Per-flight variances range from 0.78 to 1.30 (M6: 0.57 to 1.75), so the error level differs somewhat between flights.

### Sequential error — fig3_background_leg_offsets
(a) The fitted error that wanders in flight time, ê = σ_t² K_t G⁻¹ d, along each flight (stacked; gaps are turns), from −0.07 to +0.13 ppm, rms 0.036 ppm. This is the part of the misfit the model treats as error rather than flux: the level difference between the plane background and the data, plus slower drifts and jumps along the flight. It is largest early in 26 Jul #1 and around the first hour of 28 Jul #2. (b), (c) Reference-run analyses of what correlates with the leg offsets (§28.3) and of outlier screening (§23).

### How the error σ's are chosen — fig_sigma_fit (optional)
Each parameter of R is chosen by maximising the marginal likelihood, log p(d | θ) = −½ dᵀG⁻¹d − ½ log det G + const, with G = H Sₐ Hᵀ + R(θ) (`M6_ERROR_MODEL.md` §3). Each panel varies one parameter with the others at their fitted values. It shows the data-fit term (blue), the complexity penalty (orange) and their sum (black), which peaks at the fitted value, where χ² = 1.00: white noise 2.5 ppb, sequential error 38.4 ppb, 40 km mismatch 13.8 ppb, correlation time 8.7 min. All four are well determined; moving any of them to the ends of the plotted range costs hundreds to thousands of log-likelihood units.

### Why this error model — table2_error_models
Marginal-likelihood comparison of the leg-offset error models (`ERROR_MODEL_COMPARISON.md`). M6 is the best of those: +7,440 log-likelihood units over the original error model, no biased legs, 80% of along-leg flux gradients kept. The continuous-time model goes beyond the table: on the same data it fits 1,633 units better than M6, keeps 74% of along-leg flux gradients (73% for the same kernel in along-track distance), and gives the same sector split (Fig. 1b; `BACKGROUND_ABLATION.md` §5.1).

### Prior sensitivity — fig8_prior_sensitivity
(a) Core-domain prior and posterior ±1σ for the M3T, EDGAR and EPA priors: 544 ± 16, 424 ± 4 and 409 ± 4 Gg yr⁻¹. The posterior follows the prior. (b) NYC-box posterior under each prior test:
- inventory (M3T 89, EDGAR 73, EPA 65)
- prior correlation length (all sectors 5 km: 88; all sectors 20 km: 48; natural gas 20 km only: 50; landfill, wastewater and other 20 km: 81)
- EDGAR and EPA with M3T-matched prior uncertainty (62, 47)
- prior-covariance scale α for the core emissions (α = 0.1 → 127, α = 16 → 45)

The control prior correlation is natural gas 5 km, other sectors independent. Values: `nyc_box_sensitivity.csv`.
**Caveat for the low end.** Under this error model the loosest prior (α = 16, NYC box 45) still contains −57 Gg yr⁻¹ of negative emissions inside the NYC box, and α = 4 (65) contains −23, so those values are partly unphysical. The 20 km-correlation solution (48) now has little negative flux (−5) and is not rejected by the towers (Fig. 9), unlike under M6. The sensitivity to prior correlation still comes from the natural-gas field.

### Independent evaluation — fig9_tower_evaluation
NYC in situ towers, July–August 2023, measured vs simulated (footprint × prior or posterior emissions). (a, b) Mineola (urban) and LDEO (rural control): afternoon daily-mean enhancement, each relative to the site's own lowest 10% of the previous 24 h. (c) Timing: correlation of measured and simulated hourly afternoon enhancement at Mineola and Rutgers, with scenarios ordered by NYC-box emissions.
- The towers cannot separate the posterior (89; Mineola r 0.63 on flight days) from the prior (149; 0.66) or from a solution without any leg-scale error term (123; 0.65).
- They disfavour the loosest prior (α = 16; all-days r 0.07).

(d) The absolute level at Mineola depends on a 30–48 ppb offset between the rural background sites, so it cannot test the totals.

### Synthesis — fig10_synthesis
(a) Scorecard by error source: background; retrieval (path length/DEM, HRRR meteorology × absorption, instrument calibration); transport; prior; noise. Each row gives the tests, the finding and a status. (b) NYC-box posterior under each modelling assumption:
- **without a leg-scale or sequential error term:** 76–146 (reference error model across 9 background choices) or 119–142 (all broad additive terms removed)
- **with one:** 83–89. The continuous-time error (89, recommended), M6 (84), and the M6 checks (background constructions, plane-only background, pinned per-flight offset, Student-t errors, time-correlated legs)
- **prior choices under the continuous-time model:** 45–88

Take-home: (1) white noise + an error wandering in flight time + a 40 km mismatch explains the residuals better than per-leg offsets; (2) the NYC box is ≈ 89 Gg yr⁻¹ (85 with leg offsets) whatever the background construction; (3) about 35 Gg yr⁻¹ depends on treating leg-scale or sequential error as error, and the prior's uncertainty and inventory move it further.

### Conclusions — fig_conclusions
NYC-box (40.4–41.1° N, 74.3–73.5° W) CH₄ emissions by sector (left) and in total (right), in Gg yr⁻¹ (top axis: t h⁻¹). Open grey circle: M3T prior; blue: HALO posterior ± 1σ under the best-fitting error model; arrow: prior → posterior. Orange squares and green triangles mark the EDGAR (2022) and EPA gridded (2020) inventories as the inversion uses them. HALO lowers the total from 149 to 89 ± 8. Most of the reduction is wastewater (47 → 12 ± 5), which brings it into line with EDGAR (16) and EPA (13). Natural gas falls from 77 to 56 ± 7 but stays above both inventories and depends on the prior (Fig 8). Landfill moves little (18 → 14 ± 3). "Other" is unconstrained by the flights.

### Not in the poster set
All other figures are in `presentations/archive/` (see its README):
- **The M6 versions of this poster set:** in `archive/m6/`, with `_m6` suffixes. Their captions are below.
- **Figs. 4–6 and Table 1 (v2):** supporting detail.
- **Fig. 7:** superseded by the prior table and maps.
- **The reference-error-model figures:** `_reference` suffix.

---

## Earlier poster set (M6 error model; archived in archive/m6/)

These captions describe the M6 versions, now in `archive/m6/` with an `_m6` suffix (e.g. `fig8_prior_sensitivity_m6.png`). They can be regenerated with `--variant m6`.


These are the figures for the poster. All results use the M6 observation-error model unless stated: white measurement noise, an independent offset per survey leg, and a model–data mismatch correlated over 40 km (`M6_ERROR_MODEL.md`; RESIDUAL_INVESTIGATION.md §35–38). Results are exact re-solves from the control inversion's saved factors: M3T prior, six flights, 8,078 receptors, 52 legs. The NYC box is 40.4–41.1 °N, 74.3–73.5 °W and the core domain 39.9–42.1 °N, 76.9–72.5 °W. Headline: NYC-box CH₄ emissions 84.5 ± 8.2 Gg yr⁻¹ (M3T prior 149).

### Method — fig0_inversion_flowchart_poster (optional: fig0_inversion_configurations)
The inversion in five steps. **Orange: fitted first, then held fixed.** (1) The background is a lower-envelope plane per flight, fitted to the 50% of receptors least sensitive to the core domain, plus pre-fitted leg offsets. The headline result uses them, but they are redundant with the leg term in R: without them, and without the per-flight offset, the NYC box is 86.0 instead of 84.5. (2) Enhancements z = XCH₄ − background. **Blue: solved jointly.** (4) Per-cell emission scale factors for four sectors (natural gas, landfill, wastewater, other), buffer emissions outside the core, and an offset per flight (also redundant with the leg term). **Light blue: error covariance, σ's fitted by likelihood.** (3) R = 4.5 ppb measurement noise + one offset per survey leg + 26 ppb mismatch correlated over 40 km.
`fig0_inversion_configurations` shows, for each configuration, where each term lives (fixed background, state vector, R, or absent): reference run, M6, simplified M6, time-correlated legs, a continuous error in flight time, and no leg-scale terms. The continuous-time error is the best-fitting model (+1,633 log-likelihood units over M6 on the same data) and gives 89.2 ± 7.7. It also gives each configuration's NYC box and fit. Putting a term in the state or in R gives the same flux posterior; R lets its σ be fitted.

### Priors — fig_prior_emission_maps and table_prior_inventories
Total CH₄ flux of the three priors as the inversion uses them, regridded to its grid and time-invariant: EDGAR (2022), EPA gridded (2020) and M3T (Pitt et al., 2024). One colour scale, 0–0.2 µmol m⁻² s⁻¹. Blue: inversion core domain; dashed: NYC box. The table gives each prior's NYC-box and core totals by sector in t h⁻¹ (Gg yr⁻¹ in brackets). NYC box: EPA 7.5 (66), EDGAR 8.4 (74), M3T 17.0 (149). M3T is about twice the other inventories over the city; the largest differences are natural gas and wastewater. Native resolution 0.1° for EDGAR and EPA, 0.01° for M3T.

### Fluxes — fig1_flux_scale_factors
(a) Posterior/prior scale factors by sector for the six-flight joint inversion under the **best-fitting error model**, a continuous error in flight time (white noise + an exponential-in-time term, τ ≈ 9 min + a 40 km mismatch, no leg offsets; +1,633 log-likelihood units over M6 on the same data; RESIDUAL_INVESTIGATION.md §38.4). Natural gas 0.88, landfill 0.88, wastewater 0.48, other 1.00, core total 0.88 (core 619 → 545 ± 17 Gg yr⁻¹; NYC box 89.2 ± 7.7). Grey bars: range of single-flight inversions (reference error model, §19); green ticks: 9 Aug alone.
(b) The same scale factors under the reference error model, M6, and the continuous-time model. M6 and the continuous-time model agree within 0.04 in every sector: the sector split does not depend on how the leg-scale error is modelled. The reference model differs mainly for landfill (1.06). The posterior σ reflects the prior's structure: "other" cannot move because its independent per-cell errors average out over ~119,000 cells. Values: `bayes_opt/figures/m6/scale_factors_time.csv`, `scale_factors_m6.csv`.

### Residuals — fig2_residual_maps
Posterior residual (observed minus modelled enhancement) at every receptor under M6. Median |residual| 14 ppb, 95th percentile 56 ppb. Under M6, χ² = 1.00, no leg is significantly biased, and the remaining spatial structure is within the fitted 40 km mismatch.

### Background and leg offsets — fig3_background_leg_offsets
(a) Per-leg offsets: the fixed background offsets plus the M6 jointly fitted leg offsets. (b), (c) Reference-run analyses of what correlates with the offsets (§28.3) and of outlier screening (§23). The background-ablation study (`BACKGROUND_ABLATION.md`) found that under M6 the background construction does not matter. Across 216 variants (selection metric, eligible fraction, surface degree, envelope quantile, pre-fitted leg offsets on or off) the NYC box stays at 84–86 Gg yr⁻¹, against 76–146 under the reference error model.

### Why M6 — table2_error_models
Marginal-likelihood comparison of observation-error models (`ERROR_MODEL_COMPARISON.md`). M6 gains 7,440 log-likelihood units over the original error model, leaves no biased legs, and keeps 80% of along-leg flux gradients. Per-leg ramps fit better but absorb flux gradients; freeing the prior scale gives unphysical totals.

### How the error σ's are chosen — fig_sigma_fit (optional)
Each σ in R is chosen by maximising the marginal likelihood of the data, log p(d | σ) = −½ dᵀG⁻¹d − ½ log det G + const, with G = H Sₐ Hᵀ + R(σ). Each panel varies one M6 σ with the other two held at their fitted values (exact re-solves from saved factors; `bayes_opt/scripts/sigma_likelihood_profiles.py`). It shows the change in the data-fit term (blue, rises with σ), the complexity penalty (orange, falls with σ) and their sum (black), which peaks at the fitted value, where reduced χ² = 1.00.
- **White noise (4.5 ppb) and the 40 km mismatch (25.7 ppb)** are sharply determined: halving or doubling either costs thousands of log-likelihood units.
- **The leg-offset σ (13.2 ppb)** is only weakly pinned: anything from about 7 to 28 ppb is within 15 units of the best fit. That is consistent with §38, where the size of the leg-scale term trades off against the per-flight offset and the pre-fitted leg offsets.

### Prior sensitivity — fig8_prior_sensitivity
(a) Core-domain prior and posterior ±1σ for the M3T, EDGAR and EPA priors under M6. The posterior follows the prior: 545 ± 17, 425 ± 4 and 408 ± 4 Gg yr⁻¹. (b) NYC-box posterior under each prior test, all under M6:
- inventory (M3T 84, EDGAR 73, EPA 64)
- prior correlation length (all sectors 5 km: 82; all sectors 20 km: 20; natural gas 20 km only: 22; landfill, wastewater and other 20 km: 74)
- EDGAR and EPA with M3T-matched prior uncertainty (54, 32)
- prior-covariance scale α for the core emissions (α = 0.1 → 130, α = 16 → 5)

The control prior correlation is natural gas 5 km, other sectors independent. Values: `nyc_box_sensitivity.csv`.
**Caveat for the low end.** The values below about 45 Gg yr⁻¹ consist largely of negative emissions inside the NYC box: −86 Gg yr⁻¹ at α = 16 and −29 Gg yr⁻¹ with 20 km correlation. The towers also reject the 20 km solution (Fig. 9). So the physically meaningful range is about 45–130 Gg yr⁻¹. The prior-correlation sensitivity comes almost entirely from the natural-gas field: correlating natural gas over 20 km alone sends NYC natural gas to −21 Gg yr⁻¹.

### Independent evaluation — fig9_tower_evaluation
NYC in situ towers, July–August 2023, measured vs simulated (footprint × prior or posterior emissions). (a, b) Mineola (urban) and LDEO (rural control): afternoon daily-mean enhancement, each relative to the site's own lowest 10% of the previous 24 h. (c) Timing: correlation of measured and simulated hourly afternoon enhancement at Mineola and Rutgers, with scenarios ordered by NYC-box emissions. The towers rule out the lowest-emission solutions (Mineola r ≈ 0.1 at α = 16) but cannot separate the M6 posterior (r 0.63 on flight days) from the prior (0.66). A solution without any leg-scale error term (NYC box ≈ 123) also scores 0.65 (`scores_background_variants.csv`). (d) The absolute level at Mineola depends on a 30–48 ppb offset between the rural background sites, so it cannot test the totals.

### Synthesis — fig10_synthesis
(a) Scorecard by error source: background; retrieval (path length/DEM, HRRR meteorology × absorption, instrument calibration); transport; prior; noise. Each row gives the tests, the finding and a status. (b) NYC-box posterior under each modelling assumption. Without a leg-scale error term it is 76–146 (reference error model across 9 background choices) or 119–142 (all broad additive terms removed). With one it is 83–89 (M6 family: background constructions, plane-only background, pinned per-flight offset, Student-t errors, time-correlated legs, and the best-fitting continuous-time error). Prior choices span 5–82. Take-home: (1) white noise + per-leg offsets + a 40 km mismatch explains the residuals; (2) with that model the NYC box is ≈ 85 Gg yr⁻¹ whatever the background construction; (3) about 35 Gg yr⁻¹ depends on treating leg-to-leg jumps as error, and the prior's uncertainty and inventory move it further.
**Leg-scale caveat.** The data strongly require a leg-scale or flight-sequential error term: removing it costs about 1,400 log-likelihood units. A continuous error in flight time fits better still (+1,649), with the NYC box at 89 ± 8. That error follows the flight sequence, not geography, but instrument drift and along-track transport error cannot be told apart, and the towers cannot choose between 85 and 123 Gg yr⁻¹.

### Not in the poster set
All other figures are in `presentations/archive/` (see its README):
- **Figs. 4–6 and Table 1 (v2):** supporting detail; Fig. 10a covers Table 1.
- **Fig. 7:** superseded by the prior table and maps. It treats Pitt separately and uses a different city box.
- **Fig. 0 slide flow and detailed flowchart (v3).**
- **The reference-error-model versions of Figs. 0–3, 5 and 8:** archived with a `_reference` suffix; captions below.

---

## Earlier figure set (reference error model; through 2026-12-01)

These figures are in `presentations/archive/` (see its README). The reference-error-model versions of Figs. 0–3, 5 and 8 and `nyc_box_sensitivity.csv` are archived with a `_reference` suffix, for example `fig8_prior_sensitivity_reference.png`; Figs. 4, 6 and 7 and Table 1 keep their names.

## Figure 0 — Inversion procedure (fig0_inversion_flowchart)
Five steps, following `bayes_opt/halo_oe` and the reference-run settings (RESIDUAL_INVESTIGATION.md §27; full details in INVERSION_METHODS.md). **Orange: fitted first, then held fixed.** (1) The background is a plane per flight, fitted to the lower envelope of the 50% of receptors least sensitive to the core domain, plus one offset per survey leg (52 legs) smoothed in time. (2) The enhancement z = XCH₄ − background. These background terms are not re-estimated in the solve, so their uncertainty does not reach the posterior. **Blue: fitted jointly.** (4) The Bayesian inversion solves together for per-cell emission scale factors in four sectors (M3T prior), coarse buffer emissions outside the core, and one additive offset per flight (prior σ 0.02 ppm, template value). (3) The observation-error covariance R is measurement error plus along-track-correlated model mismatch, block-diagonal by flight. Optional receptor screening (water-dominated footprints > 20 %, leg-edge artefacts, 3σ outliers) was off in the reference run. Table 1 (`table1_tests_summary`, `TESTS_TABLE.md`, `tests_summary.csv`) lists every sensitivity test. **Updated versions (2026-12-01):** `fig0_inversion_flowchart_detailed_v2` (prior box: EDGAR/EPA alternatives now inverted, §33.2; R box: correlation lengths 0.75–40 km tested, §34.5; leg-exclusion screening option, §33.5), `table1_tests_summary_v2` / `TESTS_TABLE_v2.md` / `tests_summary_v2.csv` (38 tests through §34) and `table1_tests_highlights_v2` / `TESTS_HIGHLIGHTS_v2.md` / `tests_highlights_v2.csv` (14 rows, 24 × 28.3 in). The streamlined and poster flowcharts are unchanged.

## Figure 1 — Flux results (fig1_flux_scale_factors)
**(a)** Posterior/prior scale factors by emission sector for the six-flight joint inversion (dots; values from §19/§32.2). Grey bars show the range of the six single-flight inversions (§19). Tick marks show 9 Aug alone (§19), whose footprints are only weakly sensitive to landfill, natural-gas and wastewater cells, so its estimate stays near the prior. The dashed line is the prior (1.0). The single-flight range for the total is not documented and is not drawn.
**(b)** The same scale factors for the baseline joint run and for two re-solves that exclude receptors with >20% footprint water fraction, at observation-error correlation lengths of 1.5 and 2.25 km (§32.2; 2,219 of 8,078 receptors excluded). Reduced χ²: 0.757 / 0.704 / 0.557.
*Caveats:* the prior is the M3T inventory with leg offsets on. No error bars are drawn. Posterior 1σ and absolute totals for the reference run are now in `bayes_opt/figures/inventory_comparison/totals.csv` (core total 618 → 561 ± 17 Gg yr⁻¹; scale-factor σ = post_sd / prior, e.g. natural gas 0.857 ± 0.043). §33 shows that this σ understates the real uncertainty by about an order of magnitude (Fig. 8).

## Figure 2 — Residuals (fig2_residual_maps)
Posterior residual z − Hx̂ (observed minus modeled XCH₄ enhancement, ppm) at every receptor in the six-flight joint inversion with per-leg background offsets. Data are from the CSV, plotted on a Natural Earth 1:10m basemap (land, ocean, coastline, state lines; star = Manhattan; Lambert conformal projection). The colour scale is centred at 0 and clipped at ±0.06 ppm, which covers about 98% of receptors (|resid| 95th percentile 0.052, 99th 0.079). Status labels follow §"Current status": explained = 26 Jul #2 (leg offsets) and 9 Aug (footprint resolution); partial = 26 Jul #1; open = 28 Jul #1, 28 Jul #2, 5 Aug. More than 99% of residual variance was invariant across a 48-bundle error-model sweep (§1).

## Figure 3 — Background fitting and leg-dependent offsets (fig3_background_leg_offsets)
**(a)** Fitted per-leg background offsets (Gaussian-process kriging in elapsed time, added to the per-flight lower-envelope planar background fitted on domain-insensitive receptors). Values are from the CSV: 52 legs (8/8/8/8/10/10). Leg offsets resolved the residual banding on 26 Jul #2 and improved 26 Jul #1 (§3). Continuous per-receptor kriging gave a further ~11–12% RMS reduction, which plateaued for correlation lengths from 0.05° to 10° (§4.2). A wind-relative background gave no gain once fitted honestly (§4.1).
**(b)** Pooled correlation of the flight-demeaned leg offset with candidate drivers (52 legs, §28.3). Filled markers have p < 0.05. Elapsed time is measured from actual takeoff.
**(c)** Residual RMS without and with 3σ innovation-based outlier screening (single-flight runs, 2.25 km observation-error correlation length, leg offsets on; §23). The labels give the number of receptors flagged.

## Figure 4 — Transport sensitivity tests (fig4_transport_sensitivity)
**(a)** Summed log-likelihood over 15 landfill/WWTP plume events as a function of observation-error correlation length, relative to 1.5 km (§15). The likelihood is invariant to prior correlation length (0–3 km). Rotating footprints by ±30° improves it by at most +0.15 (§18, shaded band). The rise beyond ~3 km is likely confounded with leg-level background bias (§15); the targeted decay-curve estimate is ~2.25 km (§14b).
**(b)** Along-track half-max decay length of footprint self-similarity per flight (§20, phase 1).
**(c)** HRRR − HALO lidar boundary-layer height, mean over receptors at receptor resolution (§30.3).
**(d)** Modeled − observed along-track autocorrelation at lags ≤ 30 s, for the whole flight (open) and for plume receptors only (filled; §20, phase 2). A positive gap means the modeled enhancements are smoother along-track than the observations. Joint vs single-flight fitting was also ruled out: residual correlation r = 0.995–1.000 (§19).

## Figure 5 — Excluding water-affected footprints (fig5_water_exclusion)
**(a)** 28 Jul (flight 2) receptors on the Natural Earth basemap, coloured by footprint water fraction (CSV). The 477 receptors above 20% are outlined and excluded in the re-solve (1,347 → 870; §32.3).
**(b)** Mean flight-demeaned posterior residual in bins of footprint water fraction (CSV; bins with ≥20 receptors). 5 Aug footprints all have ≥5% water, and 9 Aug has no bin above 30% with ≥20 receptors. The dotted line marks the 20% exclusion threshold.
**(c)** Within-leg mean offset between receptors over water and over land (§28.4). All six flights have p < 0.02, with opposite signs on different flights.
**(d)** Residual RMS before (open) and after (filled) re-solving with footprints >20% water excluded (§32.3; for 26 Jul #1 the excluded-run RMS 0.0297–0.0298 is plotted as 0.02975). Labels give the RMS change and the fraction of receptors dropped. Only 28 Jul #2 improves materially (−22%). 5 Aug loses 49% of its receptors and does not improve.

## Figure 6 — Unexplained point sources (fig6_point_sources)
**(a)** GHGRP/LMOP landfills inside the M3T prior grid, from `figures/emissions_point_source_audit_landfill.csv` (§21). Dots: facility represented in `m3t_option_1.nc4` (nearest cell non-zero; 55 GHGRP + 1 LMOP). Crosses: facility on a zero cell (10, all GHGRP, last reporting 2012–2018). Open circles: residual clusters with near-zero prior mass in all four sectors (centroids from §9: 28 Jul #2 at 40.51, −74.14; 5 Aug at 40.69, −74.32; 9 Aug at 40.72, −74.49 and 40.58, −74.64). The 28 Jul #1 zero-mass residual (§5) has no recorded centroid and is not drawn. Diamond: the 28 Jul #1 event at 40.556, −74.179, where landfill method variants disagree 36× at a cell ~1–3 km away (16.6 vs 0.46 µmol m⁻² s⁻¹; §16). The 28 Jul #2 circle and the diamond overlap near Staten Island. No missing landfill lies within 5 km of an open residual cluster. The nearest pair, Blydenburgh Road and Smithtown, are 5.1 and 11.2 km from 28 Jul #2's Long Island cluster. For wastewater, 1,362 of 1,363 facilities are represented.
**(b)** Why the 10 landfills are missing. M3T's non-reporter carry-forward (`landfills.py` lines 102–110) rescues only facilities flagged `STOPPED_REPORTING_UNKNOWN_REASON` (757 of 21,187 non-null rows in the GHGRP facility table). Facilities flagged `STOPPED_REPORTING_VALID_REASON` (20,430 rows) drop out of the prior once their last active year passes, even though closed landfills keep emitting.
**(c)** Spread in predicted enhancement across M3T method variants (landfill: reported / generation_first / collection_first; wastewater: CWNS/DMR × GHGI/Moore × national/state septic), divided by each event's typical unexplained gap, for 15 landfill/WWTP-dominated events (§16). Only per-event summary values are documented: the median and maximum of 14 events, plus the outlier.
*Tests that came back null for lack of power:* single-cell amplification at 11 events on 5 Aug (posterior shift < 0.5σ in all; a ~1 km cell's leverage ≈ 1e-4 ppm per unit scale factor vs σ_obs = 0.02 ppm; §14a). Re-adding Blydenburgh Road and Smithtown at their last-reported emissions (posterior within 0.7σ of zero; 19 of 114 and 35 of 144 nearby receptors sensitive; §22.1). The 28 Jul #2 residual there is a ~50 km monotonic along-leg gradient, not a localized plume shape.

## Figure 7 — Sensitivity to the prior inventory (fig7_prior_inventory_spread)
Core-domain (39.9–42.1 °N, 76.9–72.5 °W) prior emissions by sector for the three alternative inventories in `nyc_ch4_emissions.h5` (EDGAR, EPA gridded, and Pitt et al. (2024), the NYC inventory of Pitt et al., *Environ. Sci. Technol.* 58, 9147–9157, doi:10.1021/acs.est.3c10307), computed here as Σ(flux × exact cell area) over cells inside the core. Sub-categories are grouped with the halo_oe keyword rules for natural_gas, landfill and wastewater, and everything else goes to "other". The M3T prior totals are the saved flux report of bundle `runs/tune_0.03ppm_5km` (printed in `notebooks/saved_bundle_analysis.ipynb`). The M3T posterior applies the six-flight joint scale factors (Fig. 1). Conversion: 1 µmol s⁻¹ = 5.0593e-7 Gg CH₄ yr⁻¹; the inventory file is assumed to be in µmol m⁻² s⁻¹ like M3T. Values are in `prior_inventory_totals_core.csv`.
**Posterior results (added 2026-12-01).** Panel content is prior spread only, but six-flight inversions with EDGAR and EPA as the prior have since been run (RESIDUAL_INVESTIGATION.md §33.2; `runs/inv_edgar_6flight`, `runs/inv_epa_6flight`, both with M3T's four groups). Core total, prior → posterior ±1σ: M3T 618 → 561 ± 17, EDGAR 426 → 424 ± 4, EPA 410 → 408 ± 4 Gg yr⁻¹; reduced χ² 0.7568 / 0.7573 / 0.7570. The posterior core total therefore follows the prior; see Fig. 8. Pitt et al. (2024) was not inverted. **Coverage caveat.** The Pitt et al. (2024) field is non-zero in only 58% of core cells (extent 39.51–41.99 °N, 75.67–72.12 °W). It has no emissions in the western core or north of 42 °N, so its core total understates it relative to EDGAR (100% of cells) and EPA (97%). Over a New York City box (40.45–41.0 °N, 74.3–73.65 °W) the totals are Pitt 112, EDGAR 55 and EPA 57 Gg yr⁻¹. Pitt is about 2× higher over the city, consistent with that study's finding that thermogenic emissions are underestimated. Using `pitt` as the prior would also leave 42% of core cells with zero prior and, with multiplicative scale factors, no way to receive emissions. The M3T NYC-box value needs the M3T file, which is not in the folder. Table: `prior_inventory_totals_core.csv` (core totals by sector, fraction of core cells with emissions, NYC-box total).
Grouping caveat: the `ng_` keyword also catches EDGAR's "Aviation landing_and_takeoff" and "climbing_and_descent" (negligible mass), and "waste burning" places EDGAR's "Agricultural waste burning" in landfill.

## Figure 8 — Prior sensitivity of the posterior (fig8_prior_sensitivity)
**(a)** Core-domain CH₄ emissions, prior (open circles) and posterior ±1σ (filled), for six-flight joint inversions with the M3T, EDGAR and EPA (GEPA) priors (RESIDUAL_INVESTIGATION.md §33.2; `bayes_opt/figures/inventory_comparison/totals.csv`). All three fit the data equally well (reduced χ² 0.757) with the same residual pattern (r ≥ 0.994). The posterior follows the prior, and the ±1σ intervals do not overlap: the reported σ understates the real uncertainty.
**(b)** Posterior emissions in the NYC box (40.4–41.1 °N, 74.3–73.5 °W) across every prior and error-model test in §33–34. Rows: prior inventory (§33.2); prior correlation length on all categories (§33.3); dropping persistent bad legs (§33.5); model–data mismatch re-tuned to reduced χ² = 1 at 1.5 km (§34.5, interpolated between grid points of `mdm_retune.csv`); prior-covariance scale α at the best-fit R (measurement σ 0.005 ppm, 40 km mismatch; maximum-likelihood row of `mdm_sa_scale.csv` for each α). Error bars are posterior ±1σ where the source tables report it; open circles are the EDGAR/EPA priors; the dashed line is the M3T prior (149 Gg yr⁻¹); the shaded band spans all posteriors (40–131 Gg yr⁻¹). The NYC box is below the M3T prior in every test, but its value is not determined by these data alone. Values: `nyc_box_sensitivity.csv`.
