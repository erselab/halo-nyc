# The M6 observation-error model: mathematical setup

M6 changes only the observation-error covariance $\mathbf R$. The forward model, the state and the prior are the same as in the reference inversion. All six flights are solved jointly: $n = 8{,}078$ receptors on 52 legs. M6 was selected by marginal likelihood  the comparison is in [ERROR_MODEL_COMPARISON.md](ERROR_MODEL_COMPARISON.md) (Table 2) and the derivation in `bayes_opt/RESIDUAL_INVESTIGATION.md` §35–36.

## 1. Data

The observed quantity is the column enhancement: the receptor's XCH₄ minus a fixed background.

$$
\mathbf z = \mathbf y - \mathbf b
$$

- $\mathbf y$ is the HALO XCH₄ at each 1 km receptor.
- $\mathbf b$ is the background. It is fixed before the solve and built in three steps for each flight (`halo_oe.background.receptor_background`):
  1. **Eligible receptors.** The 50% of receptors with the lowest domain sensitivity, defined as the unweighted Jacobian row sum over the core.
  2. **Plane.** A plane in (lat, lon) fitted to the lower envelope of the eligible receptors. It is refitted 5 times, each time keeping the eligible receptors whose residual is in the lowest 25% (12.5% of the flight in the end).
  3. **Leg offsets.** Each leg's 25th percentile of (observation − plane) over its eligible receptors, smoothed across legs by a Gaussian process in time (σ = 0.05 ppm, 600 s correlation).

## 2. Forward model

$$
\mathbf z = \mathbf H \mathbf x + \boldsymbol{\varepsilon}
$$

The state $\mathbf x$ has three parts:

| part | what it is | prior mean | prior covariance ($\mathbf S_a$, block-diagonal) |
|---|---|---|---|
| $s_k$, $k \in$ {natural gas, landfill, wastewater, other} | one multiplicative scale factor per category per core cell (119,316 cells each) | 1 | natural gas: σ = 1 (100%) with a spherical 5 km correlation  the other three: σ = 1, independent per cell |
| $c_f$ | one additive background offset per flight (6) | 0 | σ = 0.02 ppm, independent |
| $\mathbf u$ | buffer super-cell fluxes (2,721) | buffer prior | diagonal |

The forward operator $\mathbf H$ has matching blocks:

- **Emission categories:** each category block is the Jacobian scaled by that category's prior flux density,

$$
\mathbf H_k = \mathbf J  \mathrm{diag}(\mathbf E_k)
$$

  where $\mathbf J$ is the STILT/HRRR Jacobian (footprints, ppm per µmol m⁻² s⁻¹) and $\mathbf E_k$ is the prior flux density of category $k$.
- **Per-flight offsets:** an indicator of which flight each receptor belongs to.
- **Buffer:** the footprint aggregated to buffer super-cells.

## 3. The M6 error covariance

$$
\boldsymbol{\varepsilon} \sim \mathcal N(\mathbf 0, \mathbf R), \qquad \mathbf R = s^2 \mathbf I + \sigma_L^2\  \mathbf B \mathbf B^{\mathsf T} + \sigma_D^2\  \mathbf C_{40}
$$

- $s^2 \mathbf I$ is white measurement noise.
- $\mathbf B$ is the $n \times 52$ receptor-to-leg incidence matrix: $B_{ij} = 1$ if receptor $i$ is on leg $j$.
- $\sigma_L^2 \mathbf B \mathbf B^{\mathsf T}$ is exactly equivalent to a per-leg offset vector $\boldsymbol{\ell}$ solved jointly with the fluxes:

$$
\mathbf z = \mathbf H \mathbf x + \mathbf B \boldsymbol{\ell} + \boldsymbol{\delta} + \boldsymbol{\eta}, \qquad \boldsymbol{\ell} \sim \mathcal N(\mathbf 0, \sigma_L^2 \mathbf I)
$$

where $\boldsymbol{\delta}$ is the 40 km correlated mismatch and $\boldsymbol{\eta}$ the white noise. This leg term is separate from, and in addition to, the pre-fitted leg offsets inside $\mathbf b$.

- $\mathbf C_{40}$ is a spherical correlation in horizontal distance between receptors of the same flight. It is zero between flights.

$$
\rho(d) = 1 - \tfrac32 \frac{d}{L} + \tfrac12 \left(\frac{d}{L}\right)^3 \quad (d < L), \qquad \rho(d) = 0 \quad (d \ge L), \qquad L = 40\ \text{km}
$$

Distances are computed on a local km projection.

### Fitted parameters

The three σ's are fitted by maximising the log marginal likelihood

$$
\mathcal L(\theta) = -\tfrac12 \left[ \mathbf d^{\mathsf T} \mathbf G^{-1} \mathbf d + \log\det \mathbf G + n \log 2\pi \right], \qquad \mathbf d = \mathbf z - \mathbf H \mathbf x_a, \quad \mathbf G = \mathbf H \mathbf S_a \mathbf H^{\mathsf T} + \mathbf R .
$$

| parameter | M6 value | reference ("M0") |
|---|---|---|
| white noise $s$ | 0.0045 ppm | 0.01 ppm |
| leg offset $\sigma_L$ | 0.0132 ppm | — |
| correlated mismatch $\sigma_D$ | 0.0257 ppm at 40 km | 0.025 ppm at 1.5 km |
| prior scale $\alpha$ (multiplies $\mathbf S_a$) | fixed at 1 | 1 |

- The short-range (1.5 km) term fits to zero when the 40 km term is present, so M6 drops it.
- $\alpha$ is held at 1 because freeing it runs away: M5 and M7 in Table 2 reach $\alpha \approx 9$ and 16.

### Other error models used for comparison

All of these share the same building blocks. Each applies within a flight only; there are no correlations between flights.

- **I:** the identity, for independent white noise.
- **B:** the receptor-to-leg incidence matrix, so σ_L² B Bᵀ is one shared offset per leg.
- **C_L:** the spherical correlation above, with range L (1.5 km or 40 km).
- **T:** the per-leg ramp matrix. Column k is the receptor's position along leg k, scaled from −1 to 1, so σ_r² T Tᵀ is one linear trend per leg.
- **K_t:** an exponential correlation in flight time.

Reference run (M0):

$$
\mathbf R_{\mathrm{M0}} = s^2 \mathbf I + \sigma_a^2 \mathbf C_{1.5}
$$

Table 2 alternatives:

$$
\mathbf R_{\mathrm{M1}} = s^2 \mathbf I + \sigma_D^2 \mathbf C_{40}
$$

$$
\mathbf R_{\mathrm{M2}} = s^2 \mathbf I + \sigma_a^2 \mathbf C_{1.5} + \sigma_L^2 \mathbf B \mathbf B^{\mathsf T}
$$

$$
\mathbf R_{\mathrm{M3}} = \mathbf R_{\mathrm{M2}} + \sigma_r^2 \mathbf T \mathbf T^{\mathsf T}
$$

$$
\mathbf R_{\mathrm{M4}} = s^2 \mathbf I + \sigma_L^2 \mathbf B \mathbf B^{\mathsf T} + \sigma_r^2 \mathbf T \mathbf T^{\mathsf T} + \sigma_D^2 \mathbf C_{40}
$$

M5 and M7 are M4 and M6 with the prior covariance also scaled, with α fitted:

$$
\mathbf S_a \rightarrow \alpha \mathbf S_a
$$

No leg-scale term (background ablation; no per-flight offset either):

$$
\mathbf R = s^2 \mathbf I + \sigma_D^2 \mathbf C_{40}
$$

Time-correlated leg offsets, where t_k is the mean time of leg k:

$$
\mathbf R = s^2 \mathbf I + \mathbf B \boldsymbol{\Sigma}_{\ell} \mathbf B^{\mathsf T} + \sigma_D^2 \mathbf C_{40}, \qquad \Sigma_{\ell, km} = \sigma_J^2 \delta_{km} + \sigma_T^2 \exp\left( -\frac{\lvert t_k - t_m \rvert}{\tau} \right)
$$

Continuous error in flight time (no leg offsets), where t_i is the time of receptor i:

$$
\mathbf R = s^2 \mathbf I + \sigma_t^2 \mathbf K_t + \sigma_D^2 \mathbf C_{40}, \qquad K_{t, ij} = \exp\left( -\frac{\lvert t_i - t_j \rvert}{\tau} \right)
$$

Fitted values (ppb; all σ's by maximum likelihood except the reference run, which uses its configured values):

| model | white s | 1.5 km σ_a | leg σ_L (or jump σ_J) | ramp σ_r | 40 km σ_D | other | NYC box (Gg/yr) |
|---|---|---|---|---|---|---|---|
| M0, reference run (configured) | 10 | 25 | — | — | — | — | 85.0 |
| M0, σ's fitted | 4.1 | 22.9 | — | — | — | — | 78.4 |
| M1 | 4.3 | — | — | — | 28.8 | — | 83.7 |
| M2 | 4.4 | 19.2 | 14.7 | — | — | — | 78.6 |
| M3 | 5.2 | 12.4 | 14.8 | 28.6 | — | — | 122.7 |
| M4 | 4.8 | — | 13.8 | 22.1 | 22.7 | — | 90.6 |
| **M6** | **4.5** | — | **13.2** | — | **25.7** | — | **84.5** |
| M7 | 4.4 | — | 13.3 | — | 25.7 | α = 16.2 | 4.0 |
| no leg-scale term | 6.3 | — | — | — | 28.3 | — | 122.9 |
| time-correlated legs | 4.5 | — | 6.9 | — | 25.7 | drift σ_T 31, τ 140 min | 84.9 |
| continuous-time error | 2.5 | — | — | — | 13.8 | σ_t 38, τ 8.7 min | 89.2 |

The last three use the plane-only background and no per-flight offset (`BACKGROUND_ABLATION.md`); the others use the control's background and per-flight offset. M5 is M4 with α = 8.6 (NYC box 35.9).

## 4. Solution (linear Gaussian, observation space)

$$
\hat{\mathbf x} = \mathbf x_a + \mathbf S_a \mathbf H^{\mathsf T} \mathbf G^{-1} \mathbf d, \qquad \hat{\mathbf S} = \mathbf S_a - \mathbf S_a \mathbf H^{\mathsf T} \mathbf G^{-1} \mathbf H \mathbf S_a
$$

Regional totals $T$ are linear in the state, with an aggregation vector $\mathbf a$. Their posterior mean and variance are

$$
\hat T = \mathbf a^{\mathsf T} \hat{\mathbf x}, \qquad \mathrm{var}(\hat T) = \mathbf a^{\mathsf T} \mathbf S_a \mathbf a - \mathbf w^{\mathsf T} \mathbf G^{-1} \mathbf w, \qquad \mathbf w = \mathbf H \mathbf S_a \mathbf a
$$

The jointly fitted leg offsets and the posterior residual are

$$
\hat{\boldsymbol{\ell}} = \sigma_L^2 \mathbf B^{\mathsf T} \mathbf G^{-1} \mathbf d, \qquad \mathbf z - \mathbf H \hat{\mathbf x} = \mathbf R \mathbf G^{-1} \mathbf d
$$

## 5. Diagnostics (control, M3T prior)

- NYC box: 84.5 ± 8.2 Gg CH₄ yr⁻¹ (reference error model: 85.0 ± 7.8)
- reduced χ² = 1.00
- degrees of freedom for signal (DOFS) ≈ 23 (about 15 for the reference)
- no legs significantly biased (26 of 52 under the reference)
- about 80% of along-leg flux gradients kept

The χ² and DOFS are defined as

$$
\chi^2 = \frac{1}{n} \mathbf d^{\mathsf T} \mathbf G^{-1} \mathbf d, \qquad \mathrm{DOFS} = n - \mathrm{tr}(\mathbf R \mathbf G^{-1})
$$

## 6. Sensitivity to the background

Changing how $\mathbf b$ is built moves the M6 NYC box by less than 2 Gg yr⁻¹. The same changes move the reference-model NYC box from 76 to 146 Gg yr⁻¹. The 216 variants span the selection metric, the eligible fraction, the surface degree, the envelope quantile, and pre-fitted leg offsets on or off (`bayes_opt/figures/background_sensitivity/`).

The leg term in R is responsible: any shift that is constant along a leg is treated as error, so the flux estimate rests on structure within legs. The same property means a real enhancement that spans a whole leg is also discarded.

Removing every broad additive term at once (pre-fitted leg offsets, per-flight offset, and the leg term in R) raises the NYC box to 119–142 Gg yr⁻¹, depending on the mismatch correlation length. The data reject this by about 1,400 log-likelihood units relative to M6 on the same data. The per-flight offset alone can be dropped with no effect (86.0 Gg yr⁻¹, −16 log L), but the leg term cannot (`scripts/no_broad_terms.py`, `bayes_opt/figures/background_sensitivity/no_broad_terms.csv`).

## 7. Implementation

The reference run saves the factors needed for any re-solve. Since

$$
\mathbf G_{\mathrm{ref}} = \mathbf H \mathbf S_a \mathbf H^{\mathsf T} + \mathbf R_{\mathrm{ref}} \quad \Longrightarrow \quad \mathbf H \mathbf S_a \mathbf H^{\mathsf T} = \mathbf G_{\mathrm{ref}} - \mathbf R_{\mathrm{ref}}
$$

M6 is an exact re-solve with $\mathbf R$ swapped, not an approximation (`halo_oe.posthoc.FactorSolver`, `scripts/leg_error_structure.py`, `scripts/m6_factor_followups.py`).

### Pipeline configuration

M6 is a pipeline option (`halo_oe/obs_error.py`). In `[observations]`, with `error_model = components`:

| key | M6 | simplified M6 |
|---|---|---|
| measurement_stddev | 0.0045 | 0.0045 |
| leg_offset_stddev | 0.0132 | 0.025 |
| mdm_stddev | 0.0257 | 0.026 |
| mdm_correlation_length_km | 40 | 40 |

The simplified form also sets `[background] use_leg_offsets = false` and `[offset] n_groups = 0`. Legs are detected with the `[background]` leg settings and `flight_data_dir`.

Two further options:

- **Time-correlated legs:** `leg_drift_stddev` and `leg_drift_time_min` give the leg offsets a correlation in time, as described in [BACKGROUND_ABLATION.md](BACKGROUND_ABLATION.md) §5.
- **Background selection:** `[background] domain_sensitivity_weighting = prior` picks the background receptors by prior-weighted sensitivity.

`FactorSolver.R()` accepts the same keys, so a post-hoc re-solve and a pipeline run build the same R. Setting the M6 keys through `FactorSolver.R()` reproduces the M6 result exactly (NYC box 84.47 ± 8.25 Gg yr⁻¹, log L 26433.1).
