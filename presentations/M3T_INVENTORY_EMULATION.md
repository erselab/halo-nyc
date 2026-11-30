# Using M3T to reproduce the alternative priors (EPA, Pitt et al. 2024, EDGAR)

Sources: the Python port `M3T/python/src/m3t` (`config.py`, `sectors/*.py`, `combine.py`; latest commit "breaking out GEPA into finer resolution categories") and `halo-nyc/nyc_ch4_emissions.h5`. The Pitt et al. (2024) facts are from the paper's abstract and records (doi:10.1021/acs.est.3c10307). The paper's supplementary information (inventory versions, emission factors) was **not** read.

## Summary

| Target | Can M3T reproduce it? | How | What changes |
|---|---|---|---|
| **Pitt et al. (2024)** | **Essentially yes**: M3T generalises the same inventory design (shared author, K. Hajny; sector structure 1:1) | Config only: `inventory_year = 2019`, plus choices of method version | Coverage becomes the full HALO grid (Pitt: 39.2–42.0 °N, 75.7–72.1 °W). Pitt's four inventory versions need matching to M3T settings (SI). |
| **EPA gridded (GEPA v2)** | **Not by configuration; small code change** | Add a "GEPA-only" mode that also takes the layers M3T currently excludes on purpose | Methods become GEPA's by construction, on the HALO grid with M3T's category structure |
| **EDGAR** | **No** | M3T has no EDGAR source or proxies | Keep native EDGAR, or swap EDGAR sector fields into M3T's swap fields as a hybrid |

## 1. Pitt et al. (2024) ↔ M3T

Pitt et al. built a 0.02° × 0.02° inventory for 2019 covering New York–Newark (39.2–42.0 °N, 75.7–72.1 °W) and optimised it by sector with aircraft data. They found thermogenic emissions **underestimated by a factor of 2.3**. The ten `pitt` sub-categories in `nyc_ch4_emissions.h5` map directly onto M3T sector outputs:

| `pitt` category | M3T output (config switch) |
|---|---|
| NG_transmission | `natural_gas_transmission` (`Process_natural_gas_transmission`) |
| NG_distribution | `NG_distribution` subsectors mains/serv/MnR/meter/upset (`Process_natural_gas_distribution`) |
| NG_residential_post_meter | `NG_distribution` subsector `post_meter` (`natural_gas_res_post_meter_emission_factor`, Fischer et al. 2018, 0.5% of residential use) |
| Stationary_combustion_FF / _wood | `Stationary_combustion_sector_fossil_fuel_total_*` / `_wood_total_*` |
| Wastewater_treatment | `wastewater` |
| Landfill | `landfills` (municipal) |
| Natural | `wetlands` (Wetcharts or NWI + SOCCR1/2) |
| Other_FF | `GEPA_thermo` (mobile, coal, petroleum, upstream gas, industry) |
| Other_nonFF | `GEPA_non_thermo` (+ `GEPA_ind_landfill`) |

The current HALO prior (`m3t_option_1.nc4`) is therefore **a Pitt-type inventory extended to the full grid**. That explains why the M3T and Pitt natural-gas totals over the core are so close (182 vs 174 Gg yr⁻¹; Fig. 7). The large M3T "other" (245 vs 76 Gg yr⁻¹) comes mostly from the area outside Pitt's footprint and from GEPA/wetland layers. **The core totals in Fig. 7 compare Pitt-on-its-footprint with M3T-on-the-full-core, so they are not a clean methodological difference.** An M3T run masked to Pitt's footprint gives the like-for-like check.

**Settings to match a Pitt version.** These are M3T's switches; which combination corresponds to Pitt's version "HRB" needs the paper's SI:
- `Use_Vulcan` / `Use_ACES`: the CO₂ proxy that places combustion and distribution emissions
- landfills: `landfill_ghgrp_reported` / `_generation_first` (**M3T default**) / `_collection_first`
- wastewater: `Wastewater_use_CWNS` / `_use_DMR` (**default DMR**) × `Wastewater_Municipal_Method_GHGI` / `_Moore` (**default Moore**) × `Wastewater_national_septic` (**default**) / `_state_septic`
- `NG_distribution_by_state` (**default**) / `_by_domain`; `stationary_combustion_by_state` (**default**) / `_by_domain`
- wetlands: `Use_Wetcharts` (**default**) / `Use_SOCCR1` / `Use_SOCCR2`
- `natural_gas_res_post_meter_emission_factor`, `natural_gas_com_post_meter_emission_factor` (= 0)
- `GHGI_*` totals (`GHGI_landfill_total`, `GHGI_MnR`, `GHGI_services`, …): either `"GHGI"` or a number
- `Mass_conserving_regrid` (True in the Python port; set False to match the R numbers)

**Note on the current prior.** `m3t_option_1.nc4` was built with landfill = GHGRP `reported` + LMOP and wastewater = CWNS + Moore + national septic (NCO history; RESIDUAL_INVESTIGATION §21). Both differ from M3T's defaults (generation_first; DMR). Any new set of configurations should state these choices explicitly rather than rely on defaults.

## 2. EPA gridded (GEPA v2) ↔ M3T

`sectors/remaining_gepa.py` already reads GEPA v2. It takes only the layers M3T does not compute itself, and **deliberately excludes** stationary combustion, gas distribution and transmission, municipal landfills and wastewater to avoid double counting. GEPA carries those layers; the `epa` field in `nyc_ch4_emissions.h5` has them as "Combustion Stationary", "Natural Gas Distribution", "Natural Gas TransmissionStorage", "Landfills MSW", "Wastewater Treatment Domestic/Industrial".

An **EPA-like M3T** therefore needs:
1. `Process_landfills = Process_wastewater = Process_natural_gas_distribution = Process_natural_gas_transmission = Process_stationary_combustion = Process_wetlands_and_inland_waters = False`
2. A new switch, e.g. `GEPA_full = True`, that adds the excluded GEPA layers to the output, ideally under M3T's own output names so `build_m3t_prior.py` and the `[category_groups]` map work unchanged. This is about 20 lines in `remaining_gepa.py` plus a config field.
3. Wetlands: GEPA has no wetlands, and neither does the native `epa` field. Leave wetlands off for a faithful EPA analogue, or keep M3T wetlands to isolate anthropogenic methods.

This gives GEPA's methods on the HALO grid with M3T's category structure. The remaining differences from native `epa` would be regridding only (GEPA 0.1° → HALO grid; M3T uses nearest-neighbour refinement here, deliberately).

## 3. EDGAR

M3T has no EDGAR source, emission factors or spatial proxies; the only "edgar" hits in the repo are binary data files. EDGAR's sector definitions also differ ("Energy for buildings", "Fuel exploitation GAS", …). Options:
- keep the **native EDGAR** inversion (EDGAR covers 100% of the core, so coverage is not an issue), or
- a **hybrid**: swap EDGAR sector fields into M3T's swap fields (`GEPA_*` fine categories, or whole sectors), which tests one EDGAR sector at a time.

## 4. Proposed experiment

| run | prior | purpose |
|---|---|---|
| A | M3T as now (`option_1`: Vulcan, landfill `reported`, CWNS + Moore) | reference (`legtest_legoffset_6flight` settings) |
| B | M3T, ACES (`option_2`) | effect of the combustion/distribution placement proxy |
| C | M3T with Pitt's version settings (from SI), 2019 | M3T reproduction of Pitt |
| D | C masked to Pitt's footprint | check against native `pitt` before inverting |
| E | M3T `GEPA_full` (new switch) | EPA-method prior on the same grid and categories |
| F | native EDGAR | external check (no M3T analogue) |
| G | M3T `Create_individual_combinations = True` | **full method ensemble**: every combination of the enabled sector variants (e.g. landfill 3 × wastewater 8 × wetlands, for each proxy), with a key CSV recording which variants each raster used. Only variants switched on in the config are combined. The posterior spread across these is the within-framework prior uncertainty. |

Every run uses the same `[category_groups]` map (M3T names; M3T_PRIOR.md) and the reference configuration, changing only `[emissions] path`.

Also worth adding: `Separate_thermo = True` makes M3T write a thermogenic/non-thermogenic split. That allows a direct comparison with Pitt et al.'s finding that thermogenic emissions are 2.3× too low. **The current HALO joint inversion moves natural gas *down* (scale factor 0.857), the opposite direction**, and that contrast should be addressed before presenting the flux result.

## 5. Practical notes
- Builds need the M3T companion data (Zenodo 17328718) and Vulcan/ACES, which are staged on the cluster (`/scratch/scrowel3_lab/M3T_Processed`). The inversions need the column Jacobians. Both should run there, not on this laptop.
- `build_m3t_prior.py pack --proxy {vulcan,aces}` already packs either proxy. For C/E/G it needs `--m3t-out` pointed at each run, plus the new GEPA layer names if E adds them as new outputs.
- M3T's valid years are 2011–2023, and HALO flew in 2023. Pitt is 2019; the current `m3t_variant_run` used 2019. Choose one year, or test 2019 vs 2023 explicitly.
