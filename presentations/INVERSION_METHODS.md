# HALO–NYC CH₄ inversion: priors, background ("boundary condition") and error model, as implemented

This document was compiled by reading the code in `halo-nyc` (`bayes_opt/halo_oe/*.py`, `bayes_opt/config.ini.template`, `build_m3t_prior.py`, `nyc_ch4_emissions.h5`). Settings for the reference run, `runs/legtest_legoffset_6flight`, which is the basis of every figure, are taken from `RESIDUAL_INVESTIGATION.md` §27. That run's own `config.ini` was not readable from here. **Where §27 is silent, the value given is the template or code default and is marked as such.** The generic solver and covariance builders live in the separate `goe-inversion` package (on the external drive), which was not inspected.

---

## 1. Forward model and solve

For each receptor *i* (a ~1 km along-track average of HALO column XCH₄):

  x_obs,i = b_i + c_f(i) + Σ_k Σ_cells H_i,cell · E_k,cell · s_k,cell + Σ_buf H̃_i,j · φ_j + ε_i,  ε ~ N(0, R)

| symbol | meaning | code |
|---|---|---|
| H | precomputed column Jacobian (Harvard STILT/HRRR column footprints, `stilt/harvard_jacobians/<flight>.nc`), ppm per µmol m⁻² s⁻¹ | `pipeline.load_context` → `JacobianFile.operator` |
| E_k | prior flux density of super-category *k* (µmol m⁻² s⁻¹) on the Jacobian grid | `emissions.group_priors_on_grid` |
| s_k | **dimensionless per-cell scale factor** per category (the state); prior mean 1 | `adapters.category_blocks`; `pipeline.invert` (`method = category_fields`) |
| b_i | background, fitted from the observations **before** the solve and then held fixed (§3) | `background.receptor_background` |
| c_f | one additive background offset per flight, **solved jointly** with the fluxes (state block `bc`) | `pipeline._offset_pieces` |
| φ_j | uniform flux density of buffer super-cell *j* (nuisance state; §2.4) | `buffer.py`, `pipeline._buffer_pieces` |

The posterior is the linear-Gaussian optimal estimate x̂ = x_a + S_a Hᵀ(H S_a Hᵀ + R)⁻¹(z − H x_a), with z = x_obs − b. It is solved in observation space because n_obs (≈1,100–1,600 per flight; 8,078 for six flights) is much smaller than n_state. **Multi-flight runs** share one flux state. Each flight contributes its own Jacobian rows (`BlockRow`), its own background and `bc` offset, and its own error block; R is block-diagonal, so errors are correlated within a flight but not across flights.

**Domain and grid.** Core mask `bbox = [39.9, 42.1, −76.9, −72.5]` (lat_min, lat_max, lon_min, lon_max). The inventory grid in `nyc_ch4_emissions.h5` is 200 × 266 cells at 0.02° lat × 0.03° lon (39.51–43.49 °N, 79.985–72.035 °W). Priors are regridded by **nearest neighbour** onto the Jacobian grid (zero outside coverage).

---

## 2. Prior

### 2.1 Inventory (prior mean)
- **Reference run: M3T** (`[emissions] path = ../m3t_option_1.nc4`, `inventory = m3t`). This is built by `build_m3t_prior.py pack` from M3T output with the Vulcan CO₂ proxy ("option 1") and is converted nmol → **µmol m⁻² s⁻¹** (×1e-3) to match the Jacobian.
- The file carries 13 additive M3T fields: landfills, natural_gas_transmission, natural_gas_distribution, wastewater, stationary_combustion_fossil_fuel, stationary_combustion_wood, wetlands, and the gridded-EPA remainder split into GEPA_oil_gas_upstream, GEPA_coal, GEPA_livestock, GEPA_crop_ag, GEPA_industrial_landfill and GEPA_other.
- The alternative inventories in `nyc_ch4_emissions.h5` are EDGAR (20 sub-categories), EPA gridded (26) and the Pitt et al. (2024) NYC inventory (`pitt`, 10). **Inventories are alternatives, never summed.** Prior dependence is assessed by re-running with `--inventory`. This has been done for EDGAR and EPA (RESIDUAL_INVESTIGATION.md §33.2; `runs/inv_edgar_6flight`, `runs/inv_epa_6flight`). Both were run with M3T's four groups (`petroleum`, `coal`, `agriculture`, `combustion` emptied so they fall into `other`) because 7–8 groups ran out of memory, and with `ng_` removed from the natural-gas keywords for EDGAR. Result: the same fit and residuals as M3T (reduced χ² 0.757 in all three), but a core total that follows the prior (561 ± 17, 424 ± 4, 408 ± 4 Gg yr⁻¹). Pitt et al. (2024) was not inverted.
- `_FillValue` cells are zeroed before summing sub-categories (`emissions._fill_masked`).

### 2.2 Grouping into super-categories
Native sub-categories are mapped to groups by **case-insensitive keyword match; the first match wins and unmatched labels go to `other`** (`groups.assign_groups`). The figures show four groups (natural_gas, landfill, wastewater, other), which means the reference run used its own `[category_groups]` section. Under the default/template map, M3T's combustion layers would form a separate `combustion` group, and `natural_gas_transmission` would not match `natural gas` (M3T_PRIOR.md). **The reference run's exact keyword map needs to be read from its `config.ini`.**

### 2.3 Prior error covariance S_a (`category_fields`)
- Each group *k* has its own per-cell scale-factor field with prior mean **1** and relative σ from `[category_uncertainty]`. **Reference run: `default = 1.0`** (§27; template = 0.5).
- The spatial structure comes from `[category_spatial]` (`decomposition.category_covariance`):
  - **0 km → diagonal** (point sources at known locations: landfill, wastewater, other)
  - **> 0 → spatially correlated** via `build_spatial_covariance`. **Reference: natural_gas = 5 km, combustion = 5 km** (§27; template = 1 km). The kernel is a compact-support spherical model in great-circle distance (verified in `goe-inversion/adapters/covariance_builders.py`, `build_spatial_covariance`); the full specification is in `M6_ERROR_MODEL.md` §2.
- S_a is **block-diagonal across categories**: there is no prior cross-correlation between sectors in the same cell. A consequence, noted in §11, is that a cell whose density is split across N categories gets roughly 1/N the absolute-flux prior variance of the same density concentrated in one category.
- `[prior] scalar_stddev` / `correlation_length_km` (0.5 / 5 km in the template) apply **only** to the non-decomposed total-scalar mode and to `category_scalars`. They do not apply to `category_fields`.

### 2.4 Buffer (out-of-core emissions)
- `[buffer] enabled = true, mode = coarse, factor = 10, outer_bbox = [39, 43, −77.5, −70], stddev = 1.0, stddev_floor = 0` (§27).
- Native cells inside `outer_bbox` but outside the core are tiled into 10 × 10-cell super-cells. Each super-cell has one uniform flux-density unknown whose Jacobian column is the sum of its native columns.
- The prior mean is the area-weighted inventory flux density, and the prior σ is 1.0 × |mean|. The floor is automatic at 1e-3 × max|mean| when `stddev_floor = 0`.
- The buffer is a nuisance block, excluded from the reported core totals.

---

## 3. Background (what plays the role of the boundary condition)

The background is purely **empirical**: it is fitted to each flight's own observed columns. **No model inflow/boundary condition enters the inversion.** The WRF-GHG pipeline in the repo root (`halo_boundary_sampler.py`, `halo_column_xgas_bc.py` → `bnd/wrf_<domain>/<flt>_xbnd.h5`) is **not read** by `halo_oe` or `run_halo.py`. `background.py` (lines 34–35) notes that a model BC convolved with the column weighting function could be swapped in behind `receptor_background`.

**Step 1: per-flight lower-envelope plane** (`fit_lower_envelope_surface`)
- `method = planar`, `degree = 1` (plane in centred lat/lon degrees), `envelope_quantile = 0.25`, `n_iter = 5`.
- The fit starts as ordinary least squares and is then refitted 5 times, each time using only points whose residual is ≤ the 25th percentile. The surface tracks clean air rather than the plume.
- **Fit mask:** only receptors in the lowest 50% of *domain sensitivity* (`domain_sensitivity_quantile = 0.5`) define the plane. Domain sensitivity is the row sum of the core-masked Jacobian, H·1, which is unweighted by emissions. The plane is evaluated at all receptors.

**Step 2: per-leg offsets** (`detect_legs` + `fit_leg_offsets`; `use_leg_offsets = true`)
- **Leg detection:** an elapsed-time gap > `leg_gap_seconds = 8` s that coincides with a heading reversal about `leg_axis_deg = 45°` (NE/SW survey axis). Candidate legs with < `leg_min_size = 10` receptors are merged into the previous leg. Elapsed time is read from the raw flight files (`flight_data_dir`), because the Jacobian carries no timestamps. Receptor order is verified against lat/lon to 1e-4°. The result is 52 legs across 6 flights.
- **Raw estimate per leg:** the 25th percentile of (obs − plane) over that leg's fit-mask receptors. Noise variance is σ_n²/n + σ_leg²·max(0, 1 − n/15), with σ_n = `leg_offset_noise_stddev = 0.02` ppm and n_min = `leg_min_reliable_points = 15`. A leg with no eligible points gets variance 10⁶ and is filled from its neighbours.
- **GP smoothing across legs in time:** exponential kernel K = σ_leg² exp(−|Δt|/τ), with σ_leg = `leg_offset_stddev = 0.05` ppm and τ = `leg_correlation_time_s = 600` s. Each leg sits at its mean time. smooth = K (K + diag(var))⁻¹ raw.
- The background subtracted is b = plane + leg offset. Both are **fixed before the solve**.

**Step 3: per-flight offset in the state** (`[offset]`)
- One additive offset per flight (`bc`), prior mean 0, σ = `[offset] stddev`.
- §27 does not record the reference value; the template is **0.02 ppm**.
- `n_groups` only switches the block on or off. Any value > 0 gives exactly one offset per flight.

---

## 4. Observation error R (`obs_error.build_obs_error_covariance`)
`error_model = components`:

  R = diag(σ_meas² + σ_mdm²) with off-diagonal σ_mdm² ρ(d_ij / L)

- **Measurement error:** σ_meas = `measurement_stddev = 0.01` ppm, independent per receptor.
- **Model–data mismatch (transport + representation):** σ_mdm = **0.025 ppm** in the reference run (§27; template = 0.03). It is correlated along-track with length L = `mdm_correlation_length_km = 1.5` km. Distances are taken on a local equirectangular projection about the flight's mean position. The kernel shape ρ is supplied by `adapters.covariance_from_coordinates` (compact support per the docstring; not verified).
- The 2.25 km runs set L = 2.25 km. `error_inflation = 1.0`.
- R is **block-diagonal by flight**.
- `error_stddev = 0.02` is used only when `error_model = simple`.

**Observation screening** (`pipeline._solve_with_qc`):
- **Structural pre-mask (applied before the first solve):**
  - `flag_footprint_discontinuities` — leg-edge footprint jumps; off in the reference run.
  - `flag_water_footprint` — off in the reference run. On in the `water_excl_*` runs, where it drops receptors whose footprint-weighted water fraction exceeds 0.20. The water fraction uses HRRR's static `LAND` field mapped to the Jacobian grid (`scripts/build_jacobian_water_mask.py`). Excluded receptors still contribute to the background fit, because the flag is applied after background subtraction.
- **Residual outlier rejection:** `outlier_threshold = 0`, so it is off in the reference run. When on, `outlier_kind = innovation` normalises (z − H x_a) by √diag(H S_a Hᵀ + R), and the solve iterates up to 2 times. The `bestparams_outlier_on` runs used 3σ.

---

## 5. Outputs and units
- **Integrated totals** (`flux.estimate_fluxes`, `linear_estimate`): Σ cells area × E_k × s_k over the **core only**. Cell areas are exact spherical-band areas. The uncertainty is A Ŝ Aᵀ, including cross-category covariance; the total row is the sum of the category rows.
- **Units:** the M3T prior is explicitly µmol m⁻² s⁻¹, so totals are in **µmol s⁻¹**. The `[flux] unit_scale = 1.0` caveat in the README applied to the earlier inventories. For M3T, `unit_scale = 5.0593e-7` converts µmol s⁻¹ to **Gg CH₄ yr⁻¹** (16.043 g mol⁻¹, 365-day year). The prior core total read off the existing bar chart (~1.22e9 µmol s⁻¹) would then be **≈ 617 Gg yr⁻¹**. This is approximate; use `report.json` for the exact value.
- **Diagnostics:** reduced χ², DOFS (trace of the averaging kernel via the observation-space identity) and outlier counts.

---

## 6. Reference run vs. repository template

| setting | reference run (§27) | `config.ini.template` |
|---|---|---|
| prior inventory | m3t (`m3t_option_1.nc4`, Vulcan proxy) | m3t |
| `[category_uncertainty] default` | **1.0** | 0.5 |
| `[category_spatial]` natural_gas / combustion | **5 km** / 5 km | 1 km / 1 km |
| landfill / wastewater / other | 0 (diagonal) | 0 |
| `[observations] mdm_stddev` | **0.025 ppm** | 0.03 |
| `mdm_correlation_length_km` | 1.5 (2.25 in sensitivity runs) | 1.5 |
| `measurement_stddev` | 0.01 ppm | 0.01 |
| `use_leg_offsets` | **true** | (absent; default false) |
| leg GP σ / τ / noise / n_min | 0.05 ppm / 600 s / 0.02 ppm / 15 | defaults (same) |
| background plane | degree 1, q = 0.25, 5 iter, sensitivity quantile 0.5 | same |
| `[offset] stddev` | not recorded | 0.02 ppm |
| buffer | coarse ×10, outer [39, 43, −77.5, −70], σ = 1.0 | same |
| `[category_groups]` | custom (4 groups in output); not recorded | 7-group default map |
| outlier threshold | 0 (off) | 0 |
| water exclusion | off (on in `water_excl_*`) | off |

---

## 7. Points worth checking (from reading the code)
1. **`other` never moves (1.000 in all 18 compared bundles).** *Update (§34.3): the flights carry no information on `other` (0% variance reduction in the reference run, σ 1.2 Gg yr⁻¹; §33.3: posterior σ equals prior σ at every prior correlation length), which explains the fixed scale factor without a code fault.* With a relative σ of 1.0 this is unexpected unless `other` has σ ≈ 0, negligible sensitivity, or a keyword map that leaves it nearly empty in the core. Check `[category_uncertainty]`/`[category_groups]` in the run's `config.ini` and the `other` prior total in `report.json`.
2. **The background fit mask ignores the buffer.** Domain sensitivity is computed from the core operator only (`sens = base_f.matvec(1)`). Receptors chosen as "clean" for the plane and leg offsets can still see out-of-core emissions inside the much larger `outer_bbox`. The background may then absorb part of the signal that the buffer state is also meant to explain. Using the row sum of [H_core, H_buffer] (or H × prior) would test this.
3. **Background uncertainty is not propagated.** The plane and leg offsets are fixed before the solve. Only the per-flight `bc` offset (σ ≈ 0.02 ppm) is in the state, and nothing is added to R for background error. Posterior flux σ will therefore be optimistic, especially given the leg-to-leg offsets of up to 0.11 ppm in Fig. 3a. Options: add the leg offsets to the state with the GP covariance as their prior, or add the GP posterior variance to R.
4. **Nearest-neighbour regridding is not mass-conserving.** If the Jacobian grid differs from the 0.02° × 0.03° inventory grid, the prior totals depend on the regridding. Compare Σ area·E before and after regridding, or switch to conservative remapping.
5. **Sensitivity is unweighted.** The domain-sensitivity metric is H·1, not H·E, so it measures footprint overlap with the core area rather than expected enhancement.
6. **The WRF BCs are unused.** Testing a model inflow background (WRF `CH4_BCK` from `xbnd.h5`) against the empirical plane is an independent check of the background, and is already half-built.

---

## 8. Draft methods paragraph
Column-averaged CH₄ (XCH₄) from six HALO flights over the New York City region (26 July–9 August 2023) was averaged to ~1 km along-track receptors (8,078 in total). Column Jacobians H were computed with STILT driven by HRRR meteorology. Surface fluxes were estimated by linear-Gaussian Bayesian optimal estimation of dimensionless per-cell scale factors on each emission sector of the M3T inventory (natural gas, landfill, wastewater and other), over a core domain of 39.9–42.1 °N, 76.9–72.5 °W. Out-of-core emissions within 39–43 °N, 77.5–70 °W were represented by coarse buffer super-cells (10 × 10 native cells) with 100% relative prior uncertainty. Prior scale-factor uncertainties were 100% (1σ), diagonal for point-source sectors (landfill, wastewater) and spatially correlated over 5 km for natural gas. The background for each flight was a plane in latitude–longitude fitted to the lower quartile of observed XCH₄ at receptors in the least domain-sensitive half, plus per-leg additive offsets estimated by Gaussian-process smoothing in time (σ = 0.05 ppm, τ = 600 s); a residual per-flight offset was optimised jointly with the fluxes. The observation-error covariance combined a 0.01 ppm independent measurement error with a 0.025 ppm model–data mismatch correlated along-track over 1.5 km. Flights were assimilated jointly, with a shared flux state and block-diagonal observation error. Sector totals and uncertainties were obtained as linear functionals of the posterior mean and covariance.

*(Before using this paragraph, confirm the category grouping, `[offset] stddev`, the `other` σ, and the Jacobian grid resolution and vertical weighting against the run's `config.ini` and the Jacobian files.)*

---
**Reference.** `pitt` inventory: Pitt, J. R., et al. (2024), Underestimation of Thermogenic Methane Emissions in New York City, Environ. Sci. Technol., 58(21), 9147–9157, https://doi.org/10.1021/acs.est.3c10307
