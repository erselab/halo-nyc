# Background and broad-term ablation study

This study asks how much the HALO NYC methane inversion depends on how the clean-air background is built, and on the broad additive terms that can absorb leg- and flight-scale signal. All results come from exact observation-space re-solves from the control bundle's saved factors (`runs/inv_m3t_6flight`, M3T prior, all six flights, n = 8,078 receptors on 52 legs). The M6 error model is described in [M6_ERROR_MODEL.md](M6_ERROR_MODEL.md).

## 1. Motivation

Native-resolution HALO data (2 Hz) were checked first, for five of the six flights:

- **No outlier effect.** About 11–14% of 1 km receptors contain a raw sample more than 4 robust SD from the receptor median. That share is the same on every flight. The gap between the smoothed and median values correlates with the residual at 0.08 or less, and large-residual receptors are no more likely to contain an outlier.
- **No within-receptor covariates.** Within 1 km receptors, XCH₄ is unrelated to surface elevation, DEM, their difference, the integrated weighting function, mixed-layer height, aircraft altitude, or time. The multiple-regression R is 0.02–0.06.
- **Aircraft altitude is a proxy, not a cause.** Across receptors it correlates with the residual at −0.37 and −0.31 on 26 Jul but +0.37 and +0.25 on 28 Jul. On 28 Jul the altitude only varies by about 10 m. On 26 Jul flight 1 there is no XCH₄ step across a 1 km altitude change at matched locations.

The residual pattern traced back to the **pre-fitted leg offsets** in the background. On 26 Jul flight 1, legs 0 and 1 carry offsets of +108 and +80 ppb. That puts the background above the observations and makes their enhancements negative. Across all 52 legs:

- leg offset vs leg-mean residual: r = −0.49
- leg-mean residual vs (mean XCH₄ of domain-sensitive receptors minus mean XCH₄ of eligible receptors) on the same leg: r = 0.80

So each leg's offset is set by comparing that leg's "insensitive" receptors with its sensitive ones. This motivated testing every choice that goes into the background.

## 2. Setup

### 2.1 Data and solve

The inversion solves for the enhancement over a fixed background:

$$
\mathbf z = \mathbf y - \mathbf b, \qquad \mathbf d = \mathbf z - \mathbf H \mathbf x_a
$$

Changing the background changes only the data vector d. The prior covariance, the Jacobian and the error model are untouched, so every variant is an exact re-solve:

$$
\hat{\mathbf x} = \mathbf x_a + \mathbf S_a \mathbf H^{\mathsf T} \mathbf G^{-1} \mathbf d, \qquad \mathbf G = \mathbf H \mathbf S_a \mathbf H^{\mathsf T} + \mathbf R
$$

The term H Sₐ Hᵀ comes from the saved factors of the reference run:

$$
\mathbf H \mathbf S_a \mathbf H^{\mathsf T} = \mathbf G_{\mathrm{ref}} - \mathbf R_{\mathrm{ref}}
$$

Before running the variants, I rebuilt the control background and checked it against the saved one. They agree to 2 × 10⁻¹² ppb, and the control re-solve returns the M6 result (NYC box 84.5 ± 8.2 Gg yr⁻¹, χ² = 1.00).

### 2.2 How the background is built

For each flight, the control background (`halo_oe.background.receptor_background`) is built in three steps.

1. **Eligible receptors.** The fraction q_s = 0.5 of receptors with the lowest domain sensitivity. The control metric is the unweighted Jacobian row sum over the core domain:

$$
s_i = \sum_{j \in \mathrm{core}} J_{ij}
$$

2. **Lower-envelope surface.** A polynomial of degree p = 1 in (lat, lon) is fitted to the eligible receptors. It is refitted 5 times, each time keeping the eligible receptors whose residual from the current surface is in the lowest fraction q_e = 0.25 of the eligible set.
   - The cut does not compound across iterations. The envelope is always q_e × q_s of the flight: 143–199 receptors per flight, 12.5%.
   - The surface drops 20–35 ppb at the first refit and moves only 0.2–5 ppb over the other four, so the number of iterations hardly matters.
3. **Leg offsets.** Each leg's offset is the q_e-quantile of (observation − surface) over that leg's eligible receptors. The offsets are then smoothed across legs by a Gaussian process in time (σ = 0.05 ppm, 600 s correlation). In practice the smoothing barely changes them: the final offsets match the raw quantiles at r = 1.00.

### 2.3 Variants

Every combination of the following was run (3 × 4 × 3 × 3 × 2 = 216 variants):

| choice | values | control |
|---|---|---|
| sensitivity metric | unweighted core sum; prior-weighted core sum; prior-weighted whole-grid sum | unweighted core |
| eligible fraction q_s | 0.3, 0.5, 0.7, 1.0 (1.0 = every receptor) | 0.5 |
| surface degree p | 0 (constant), 1 (plane), 2 (quadratic) | 1 |
| envelope quantile q_e | 0.1, 0.25, 0.5 | 0.25 |
| pre-fitted leg offsets | on, off | on |

The prior-weighted metrics weight each cell by the M3T prior flux density, so they measure the prior-modelled enhancement each receptor sees:

$$
s_i^{\mathrm{prior}} = \sum_{j} J_{ij} E_j
$$

The core version sums over the core cells; the whole-grid version also includes the buffer and cells outside the domain.

Each variant was solved under two error models:

- **M6**, the selected model:

$$
\mathbf R_{\mathrm{M6}} = s^2 \mathbf I + \sigma_L^2 \mathbf B \mathbf B^{\mathsf T} + \sigma_D^2 \mathbf C_{40}
$$

  with s = 4.5 ppb, σ_L = 13.2 ppb, σ_D = 25.7 ppb, held at their fitted values. B is the receptor-to-leg incidence matrix, and C₄₀ is a spherical correlation with a 40 km range within each flight.
- **The reference model**: white noise plus a 1.5 km correlated term, with no leg term.

## 3. Results: background sweep

### 3.1 How different are the eligible sets?

Prior weighting changes which receptors are eligible, mostly on 28 Jul:

| flight | rank correlation, unweighted vs prior-weighted | overlap of eligible sets |
|---|---|---|
| 26 Jul F1 | 0.70 | 78% |
| 26 Jul F2 | 0.93 | 87% |
| 28 Jul F1 | 0.32 | 57% |
| 28 Jul F2 | 0.56 | 64% |
| 5 Aug | 0.92 | 92% |
| 9 Aug | 0.91 | 88% |

Sources outside the core make up only 1–4% of each receptor's prior signal. So the whole-grid metric gives nearly the same set as the core-only one, and New Jersey sources do not explain the 26 Jul leg 0 offset.

### 3.2 One change at a time from the control

| change | mean background shift (ppb) | rms shift (ppb) | NYC box, M6 | NYC box, reference R | NYC box, M6 without leg term |
|---|---|---|---|---|---|
| control | 0 | 0 | 84.5 | 85.0 | 82.2 |
| prior-weighted core metric | +1.5 | 18.0 | 84.8 | 107.8 | 81.5 |
| prior-weighted whole-grid metric | +0.4 | 15.9 | 84.7 | n/a | n/a |
| q_s = 0.3 | −5.8 | 17.7 | 84.8 | 106.9 | 73.7 |
| q_s = 0.7 | −1.1 | 22.1 | 84.6 | n/a | n/a |
| q_s = 1.0 | −1.3 | 22.2 | 84.7 | 93.4 | 84.1 |
| constant background (p = 0) | +1.0 | 15.8 | 84.8 | 97.6 | 83.4 |
| quadratic (p = 2) | −5.4 | 29.9 | 84.6 | 75.8 | 80.6 |
| q_e = 0.1 | −8.9 | 18.7 | 84.9 | 97.9 | 83.1 |
| q_e = 0.5 | +11.8 | 15.2 | 84.2 | 78.1 | 78.7 |
| leg offsets off | −19.5 | 28.8 | 85.5 | 146.4 | 117.9 |

NYC box values are in Gg CH₄ yr⁻¹; the M6 posterior SD is 8.2–8.3 throughout. Under M6, χ² is 0.99–1.02 for every variant.

Leg diagnostics, one change at a time:

| change | mean leg-offset size (ppb) | leg-residual rms (ppb) | r(leg offset, leg residual) | negative enhancements |
|---|---|---|---|---|
| control | 21.5 | 14.6 | −0.48 | 31% |
| q_s = 0.7 | 19.7 | 9.5 | −0.22 | 28% |
| q_s = 1.0 | 21.0 | 7.5 | −0.23 | 25% |
| quadratic | 16.8 | 18.8 | −0.19 | 27% |
| q_e = 0.1 | 22.1 | 15.2 | −0.49 | 17% |
| q_e = 0.5 | 20.9 | 11.2 | −0.38 | 50% |
| prior-weighted core | 24.2 | 13.0 | −0.43 | 31% |

### 3.3 Mean background shift by flight (ppb, one change at a time)

| change | 26 Jul F1 | 26 Jul F2 | 28 Jul F1 | 28 Jul F2 | 5 Aug | 9 Aug |
|---|---|---|---|---|---|---|
| prior-weighted core | −5.6 | −1.0 | +4.4 | +6.8 | +1.2 | +2.5 |
| q_s = 0.3 | −3.2 | +4.1 | −8.1 | −23.9 | +0.4 | −4.5 |
| q_s = 1.0 | +2.3 | +1.4 | −8.1 | +5.2 | −1.7 | −6.6 |
| constant | +1.6 | +0.9 | +6.0 | +8.4 | +0.1 | −8.2 |
| quadratic | −3.9 | +2.5 | −3.6 | +6.0 | +3.1 | −31.8 |
| q_e = 0.1 | −8.1 | −8.7 | −9.2 | −6.0 | −11.0 | −10.0 |
| q_e = 0.5 | +13.9 | +7.7 | +14.3 | +15.9 | +7.8 | +12.0 |
| leg offsets off | −28.6 | −15.1 | −17.0 | −21.6 | −13.5 | −21.3 |

### 3.4 Full grid

Across all 216 variants under M6, the NYC box has a median of 85.0 and an interquartile range of 84.7–85.3 Gg yr⁻¹. Only two variants fall outside 83–87, and both are breakdowns of the quadratic surface:

- whole-grid prior-weighted metric, q_s = 0.3, quadratic, q_e = 0.1. With the leg offsets on, the NYC box is 74.3 with χ² = 22.3; with them off, it is 111.2 with χ² = 31.2.
- With only about 40 envelope receptors per flight, the quadratic extrapolates to −1,534 and +2,230 ppb on 28 Jul flight 2.

## 4. Results: removing the broad additive terms

Three terms can absorb a shift that is uniform over a leg or a flight:

1. the pre-fitted leg offsets inside b
2. the per-flight offset c_f in the state (prior σ = 20 ppb)
3. the leg term in the M6 error covariance

Tightening the per-flight offset alone (§36.8) changed nothing, because the other terms took over. Here all three were removed together.

- The background is the surface only.
- The per-flight offset prior is set to zero:

$$
\mathbf G = \mathbf H_{\mathrm{core}} \mathbf S_{\mathrm{core}} \mathbf H_{\mathrm{core}}^{\mathsf T} + \mathbf H_{\mathrm{buf}} \mathbf S_{\mathrm{buf}} \mathbf H_{\mathrm{buf}}^{\mathsf T} + \mathbf R
$$

- The error covariance has no leg term:

$$
\mathbf R = s^2 \mathbf I + \sigma_D^2 \mathbf C_L
$$

The σ's were refitted by maximum marginal likelihood:

$$
\log p(\mathbf d) = -\frac{1}{2} \left( \mathbf d^{\mathsf T} \mathbf G^{-1} \mathbf d + \log \det \mathbf G + n \log 2 \pi \right)
$$

The fit is a joint maximisation over all the σ's; the method is in `M6_ERROR_MODEL.md` §3, "How the σ's are fitted". The correlation length L was profiled over 20–150 km. Removing the pre-fitted leg offsets changes the data (the mean innovation rises from 6.9 to 26.4 ppb). So the evidence is compared with M6 refitted on the same surface-only data.

| case (surface-only background) | NYC box (Gg/yr) | core | Δ log L vs M6 | DOFS | biased legs (z above 3) | fitted σ's (ppb) |
|---|---|---|---|---|---|---|
| M6 control (background with leg offsets) | 84.5 ± 8.2 | 545 | n/a | 23.0 | 1 | meas 4.5, leg 13.2, 40 km 25.7 |
| M6 refitted | 85.3 ± 8.3 | 546 | 0 | 22.8 | 1 | meas 4.5, leg 16.3, 40 km 25.8 |
| leg term only (c_f = 0) | 86.0 ± 8.3 | 547 | −16 | 17.7 | 1 | meas 4.5, leg 25.3, 40 km 25.8 |
| c_f only (no leg term) | 119.5 ± 8.9 | 582 | −1,409 | 20.2 | 11 | meas 6.3, 40 km 27.9 |
| all off, L = 20 km | 142.3 ± 8.9 | 617 | −1,789 | 13.9 | 34 | meas 6.1, mismatch 22.2 |
| all off, L = 40 km | 122.9 ± 8.9 | 587 | −1,441 | 14.7 | 17 | meas 6.3, mismatch 28.3 |
| all off, L = 80 km | 119.7 ± 8.9 | 582 | −1,399 | 14.8 | 3 | meas 6.3, mismatch 39.3 |
| all off, L = 150 km | 119.4 ± 8.9 | 582 | −1,399 | 14.8 | 0 | meas 6.3, mismatch 53.6 |

χ² is 1.00 for every case, because the σ's were refitted. The biased-leg test compares each leg's mean residual with its own posterior residual covariance:

$$
z_k = \frac{\bar r_k}{\sqrt{\mathbf a_k^{\mathsf T} \mathbf R \mathbf G^{-1} \mathbf R \mathbf a_k}}
$$

Here a_k averages over leg k. This version flags 1 leg in the control where Table 2 reports 0, so compare the counts between cases rather than with Table 2.

With the per-flight offset kept in M6 on the surface-only data, the fitted flight offsets are +37, +20, +13, +28, +16 and +17 ppb. These are the shifts the pre-fitted leg offsets had been absorbing.

## 5. Results: time-correlated leg offsets

The independent leg term treats every leg's offset as unrelated to its neighbours, so it discards all leg-to-leg differences. A slow drift (background, calibration) would instead correlate the offsets of legs flown close in time. This was tested on the simplified model (surface-only background, no per-flight offset) by giving the leg offsets a prior covariance with an independent jump and a time-correlated drift:

$$
\Sigma_{\ell}[k, m] = \sigma_J^2 \delta_{km} + \sigma_T^2 \exp\left( -\frac{\lvert t_k - t_m \rvert}{\tau} \right)
$$

Here t_k is the mean time of leg k, and legs on different flights are uncorrelated. The error covariance becomes:

$$
\mathbf R = s^2 \mathbf I + \mathbf B \Sigma_{\ell} \mathbf B^{\mathsf T} + \sigma_D^2 \mathbf C_{40}
$$

All σ's were refitted at each τ, and τ was also fitted directly (`scripts/leg_time_correlation.py`).

| leg-offset model | τ (min) | jump σ_J (ppb) | drift σ_T (ppb) | Δ log L vs independent | NYC box (Gg/yr) |
|---|---|---|---|---|---|
| independent | — | 25.3 | 0 | 0 | 86.0 ± 8.3 |
| drift only | 20 | 0 | 23.2 | +13.0 | 85.5 ± 8.3 |
| drift only | 80 | 0 | 29.4 | +22.2 | 84.9 ± 8.3 |
| drift only | 240 | 0 | 45.6 | +21.2 | 84.7 ± 8.3 |
| jump + drift, τ fitted | 140 | 6.9 | 31.2 | +22.7 | 84.9 ± 8.3 |

- The data prefer a drift correlated over about 1.5–2.5 hours, with a small independent jump, but only by about 23 log-likelihood units.
- The NYC box does not move (84.9 against 86.0). The exponential kernel still allows sizeable jumps between consecutive legs: at τ = 140 min, legs 20 minutes apart are correlated at about 0.87, so their offsets can still differ by about 16 ppb. The fitted offsets differ between consecutive legs by 17.5 ppb rms, the same as in the independent model.
- So correlating the leg offsets in time does not recover the roughly 35 Gg yr⁻¹ that depends on the leg term. The data want leg-to-leg jumps of that size whichever way they are parameterised.

### 5.1 A continuous error in flight time

Leg-tied offsets were then compared with an error term that has no notion of legs: an exponential kernel in flight time for every pair of receptors on a flight (`scripts/receptor_time_correlation.py`, `scripts/time_vs_distance_error.py`).

$$
K_{ij} = \exp\left( -\frac{\lvert t_i - t_j \rvert}{\tau} \right)
$$

| error term (+ white noise + 40 km mismatch) | Δ log L vs leg offsets | NYC box (Gg/yr) | along-leg flux gradient kept vs M2 |
|---|---|---|---|
| independent leg offsets | 0 | 86.0 ± 8.3 | 0.79 |
| time kernel, τ = 8.7 min | +1,649 | 89.2 ± 7.7 | 0.74 |
| same kernel in along-track distance, ℓ = 98 km | +1,654 | 89.7 ± 7.7 | 0.73 |
| same kernel in 2-D distance | −1,380 | 119.2 ± 8.9 | 0.34 |

- The continuous kernel fits far better than leg-tied offsets. Once it is included, leg jumps and altitude-dependent terms add nothing.
- It cannot be told apart from the same kernel in along-track distance. It is far better than a kernel in 2-D distance, so the error follows the flight sequence rather than geography.
- It keeps about as much along-leg flux gradient as the leg model.
- The NYC box barely changes, so the roughly 35 Gg yr⁻¹ attributed to leg-scale error is unaffected by how that error is parameterised.

## 6. Interpretation

1. **Under M6 the background construction is irrelevant to the totals.**
   - Across 216 variants the NYC box moves by less than 2 Gg yr⁻¹, apart from two broken quadratic fits.
   - Under the reference error model the same choices move it from 76 to 146.
   - χ² cannot choose among backgrounds: it is about 1 under M6, and it isn't comparable across data vectors anyway.
2. **The leg term in R is what makes M6 insensitive.**
   - Without it the spread returns (74–118 one change at a time).
   - M6 treats any shift that is constant along a leg as error, so the flux estimate rests on structure within legs.
3. **The per-flight offset is redundant; the leg-scale term is not.**
   - Dropping the per-flight offset costs 16 log-likelihood units and moves the NYC box by 1.5.
   - Dropping every leg-scale term costs about 1,400 units and raises the NYC box to 119–142.
4. **About 35 of the roughly 65 Gg yr⁻¹ reduction from the M3T prior (149) depends on modelling the legs.**
   - With some leg-scale term, from the background or from R, the posterior is about 85.
   - With none, it is about 120.
   - The evidence strongly favours treating leg-to-leg level differences as error. That is physically plausible: adjacent parallel legs sample overlapping air about 20 minutes apart. A flux field gives them consistent enhancements, so jumps between them point to time-varying background, calibration, or transport error.
   - Even so, about 120 Gg yr⁻¹ is a reasonable upper bracket for the NYC box if no leg-scale error is assumed.
5. **Specific settings.**
   - **Eligible fraction:** 0.5 has no special status. Larger fractions (0.7–1.0) halve the leg offset–residual correlation and the leg-residual rms, so each leg offset no longer rests on a few receptors.
   - **Selection metric:** prior weighting is the more defensible criterion, since the background should come from receptors that see little modelled emission. It doesn't change the M6 result, but it would matter in any model without a leg term.
   - **Surface degree:** the quadratic should not be used. The eligible receptors surround the city, so a quadratic can curve into the urban dome. It is also the only setting that breaks down.
   - **Envelope quantile:** q_e = 0.5 makes half of all enhancements negative and is too high; 0.1 is defensible but leaves less data. The iteration count hardly matters.

## 7. Files and reproduction

Run from `bayes_opt/`:

| script | purpose | outputs |
|---|---|---|
| `scripts/native_resolution_covariates.py` | 2 Hz within-receptor statistics and covariates | `figures/native_resolution/` |
| `scripts/prior_weighted_sensitivity.py` | unweighted and prior-weighted receptor sensitivities (streams each Jacobian once) | `runs/inv_m3t_6flight/domain_sensitivity_weighted.npz` |
| `scripts/background_sensitivity.py` | 216-variant background sweep under M6 | `figures/background_sensitivity/variants.csv`, per-leg CSVs |
| `scripts/no_broad_terms.py` | removing the broad additive terms, with σ refits | `figures/background_sensitivity/no_broad_terms.csv`, `no_broad_terms_legs.csv` |
| `scripts/leg_time_correlation.py` | time-correlated leg offsets, τ profiled and fitted | `figures/background_sensitivity/leg_time_correlation.csv`, `leg_time_correlation_legs.csv` |

The comparison of NYC box values across error models (one change at a time) is in `figures/background_sensitivity/nyc_box_by_error_model.csv`.

## 8. Pipeline options

Every configuration in this study can be run in the pipeline:

| setting | config key | values |
|---|---|---|
| selection metric | `[background] domain_sensitivity_weighting` | `uniform` (default), `prior` |
| eligible fraction | `[background] domain_sensitivity_quantile` | 0–1 (control 0.5) |
| surface degree, envelope quantile | `[background] degree`, `envelope_quantile` | control 1, 0.25 |
| pre-fitted leg offsets | `[background] use_leg_offsets` | `true` (control), `false` |
| per-flight offset | `[offset] n_groups`, `stddev` | `1` (control), `0` = off |
| leg term in R | `[observations] leg_offset_stddev` | 0 = off; M6 0.0132 ppm |
| time-correlated leg term | `[observations] leg_drift_stddev`, `leg_drift_time_min` | 0 = off; best fit 0.031 ppm, 140 min |
| correlated mismatch | `[observations] mdm_stddev`, `mdm_correlation_length_km` | M6 0.0257 ppm, 40 km |

The post-hoc solver (`halo_oe.posthoc.FactorSolver.R`) accepts the same `[observations]` keys.

