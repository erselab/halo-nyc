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
| $c_f$ | one additive XCH₄ offset per flight (6), in ppm | 0 | σ = 0.02 ppm (20 ppb), independent |
| $\mathbf u$ | buffer super-cell fluxes (2,721) | buffer prior | diagonal |

The forward operator $\mathbf H$ has matching blocks:

- **Emission categories:** each category block is the Jacobian scaled by that category's prior flux density,

$$
\mathbf H_k = \mathbf J  \mathrm{diag}(\mathbf E_k)
$$

  where $\mathbf J$ is the STILT/HRRR Jacobian (footprints, ppm per µmol m⁻² s⁻¹) and $\mathbf E_k$ is the prior flux density of category $k$.
- **Per-flight offsets:** an indicator of which flight each receptor belongs to.
- **Buffer:** the footprint aggregated to buffer super-cells.

### The prior error covariance

The state is the four sector scale-factor fields on the core cells, the buffer super-cell fluxes and the per-flight offsets. Its prior mean:

$$
\mathbf x = \left[ \mathbf s_{\mathrm{gas}}, \mathbf s_{\mathrm{lf}}, \mathbf s_{\mathrm{ww}}, \mathbf s_{\mathrm{oth}}, \mathbf u, \mathbf c \right], \qquad \mathbf x_a = \left[ \mathbf 1, \mathbf 1, \mathbf 1, \mathbf 1, \bar{\mathbf u}, \mathbf 0 \right]
$$

The blocks have different units, each matched by its block of H so that every block of H Sₐ Hᵀ is in ppm², like R:

| state block | units of x | units of its Sₐ block | H block |
|---|---|---|---|
| sector scale factors s | dimensionless (prior 1) | dimensionless (σ = 1) | Jacobian × prior flux: ppm per unit scale factor |
| buffer fluxes u | µmol m⁻² s⁻¹ | (µmol m⁻² s⁻¹)² | Jacobian aggregated to super-cells: ppm per µmol m⁻² s⁻¹ |
| per-flight offsets c | ppm XCH₄ | ppm² | flight incidence (0/1, dimensionless) |

The prior covariance is block-diagonal, so there are no prior correlations between sectors, between the core and the buffer, or with the offsets (`halo_oe.decomposition.category_covariance`, `halo_oe.buffer`, `adapters.covariance_builders.build_spatial_covariance`):

$$
\mathbf S_a = \mathrm{blockdiag} \left( \mathbf S_{\mathrm{gas}}, \mathbf S_{\mathrm{lf}}, \mathbf S_{\mathrm{ww}}, \mathbf S_{\mathrm{oth}}, \mathbf S_u, \mathbf S_c \right)
$$

**Natural gas: spatially correlated.** The scale factors on core cells i and j covary by a spherical correlation in great-circle distance, with range 5 km (the same kernel as the 40 km mismatch in R):

$$
\left( \mathbf S_{\mathrm{gas}} \right)_{ij} = \sigma_s^2 \rho_{5}(d_{ij}), \qquad \rho_L(d) = 1 - \tfrac32 \frac{d}{L} + \tfrac12 \left(\frac{d}{L}\right)^3 \quad (d < L), \qquad \rho_L(d) = 0 \quad (d \ge L)
$$

**Landfill, wastewater, other: independent cells.** These sources are treated as point-like, with known locations and uncertain magnitudes:

$$
\mathbf S_{\mathrm{lf}} = \mathbf S_{\mathrm{ww}} = \mathbf S_{\mathrm{oth}} = \sigma_s^2 \mathbf I
$$

Here σ_s = 1, i.e. 100% per cell (`[category_uncertainty] default = 1.0`; `[category_spatial] natural_gas = 5`, `default = 0`), over 119,316 core cells per sector.

**Buffer: one flux per 10 × 10-cell super-cell outside the core, independent.** The prior mean is the area-weighted inventory flux of the super-cell, with σ 100% of it and a floor so empty super-cells still have a finite prior (`[buffer] stddev = 1.0`):

$$
\left( \mathbf S_u \right)_{jj} = \left[ 1.0 \times \max \left( \lvert \bar u_j \rvert, \; 10^{-3} \max_m \lvert \bar u_m \rvert \right) \right]^2
$$

**Per-flight offsets: independent,** with σ_c = 0.02 ppm, i.e. 20 ppb of XCH₄ (`[offset] stddev`). This block is not an emission parameter. Each c_f is an additive XCH₄ shift applied to every receptor on flight f: its column of H is a 0/1 flight incidence (`IncidenceOperator`), so c_f is in ppm and its block of Sₐ in ppm². It adds σ_c² F Fᵀ (F the receptor-to-flight incidence matrix) to G, exactly like a term in R, which is why it is interchangeable with the leg term.

$$
\mathbf S_c = \sigma_c^2 \mathbf I
$$

**What this means for fluxes and totals.** The flux of sector k is its prior field times the scale factors, and a regional total sums cell flux times area (aggregation weights a, in Gg yr⁻¹ per µmol m⁻² s⁻¹):

$$
\mathbf f_k = \mathrm{diag}(\mathbf E_k) \mathbf s_k, \qquad \mathrm{var}(T_k) = \mathbf a^{\mathsf T} \mathrm{diag}(\mathbf E_k) \mathbf S_k \mathrm{diag}(\mathbf E_k) \mathbf a
$$

For the independent-cell sectors this reduces to a sum of squares, so a total's relative prior uncertainty shrinks as its emissions spread over more cells:

$$
\mathrm{var}(T_k) = \sigma_s^2 \sum_j \left( a_j E_{kj} \right)^2
$$

That is why "other", spread thinly over the whole domain, has almost no prior freedom. The 5 km correlation gives natural gas the largest aggregate freedom relative to its size. Resulting prior totals (Gg yr⁻¹, mean ± 1σ):

| sector | core domain | NYC box |
|---|---|---|
| natural gas | 182 ± 9 | 77 ± 8 |
| landfill | 118 ± 15 | 18 ± 4 |
| wastewater | 74 ± 13 | 47 ± 12 |
| other | 245 ± 1 | 7 ± 0.1 |
| total | 619 ± 22 | 149 ± 15 |

**Variants tested** (`BACKGROUND_ABLATION.md`, RESIDUAL_INVESTIGATION.md §33–38), each an exact re-solve except the correlation-length runs, which needed new pipeline runs because they change H Sₐ Hᵀ:

- **Prior scale α on the core emission blocks** (α = 0.1–16; offsets and buffer unchanged):

$$
\mathbf S_{\mathrm{gas}}, \mathbf S_{\mathrm{lf}}, \mathbf S_{\mathrm{ww}}, \mathbf S_{\mathrm{oth}} \rightarrow \alpha \mathbf S_{\mathrm{gas}}, \ldots
$$

- **Correlation length:** all sectors at 5 km or 20 km; natural gas alone at 20 km; landfill, wastewater and other at 20 km with natural gas at 5 km.
- **EDGAR and EPA priors with α matched to M3T's core-total prior σ** (α = 36.5 and 31.7).

The prior is Gaussian in the scale factors, so negative fluxes are allowed. At the control settings about 8 Gg yr⁻¹ of negative flux falls inside the NYC box; with loose or long-correlation priors it is much more (RESIDUAL_INVESTIGATION.md §38; a log-normal state is the planned fix).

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

### How the σ's are fitted: joint maximum marginal likelihood

**The marginal likelihood.** The state is integrated out. With the linear model and Gaussian prior and errors,

$$
\mathbf z = \mathbf H \mathbf x + \boldsymbol{\varepsilon}, \qquad \mathbf x \sim \mathcal N(\mathbf x_a, \mathbf S_a), \qquad \boldsymbol{\varepsilon} \sim \mathcal N(\mathbf 0, \mathbf R(\theta))
$$

the innovation has a Gaussian distribution that no longer involves x:

$$
\mathbf d = \mathbf z - \mathbf H \mathbf x_a \sim \mathcal N \left( \mathbf 0, \mathbf G(\theta) \right), \qquad \mathbf G(\theta) = \mathbf H \mathbf S_a \mathbf H^{\mathsf T} + \mathbf R(\theta)
$$

Its log density, as a function of the error-model parameters θ, is the log marginal likelihood:

$$
\mathcal L(\theta) = \log p(\mathbf d \mid \theta) = -\frac{1}{2} \mathbf d^{\mathsf T} \mathbf G(\theta)^{-1} \mathbf d - \frac{1}{2} \log \det \mathbf G(\theta) - \frac{n}{2} \log 2\pi
$$

The first term rewards a G large enough to explain the misfit. The second penalises a G larger than needed. `fig_sigma_fit` shows the two terms trading off for each M6 σ.

**The parameters.** For M6, θ = (s, σ_L, σ_D), and R is linear in their squares:

$$
\mathbf R(\theta) = s^2 \mathbf I + \sigma_L^2 \mathbf B \mathbf B^{\mathsf T} + \sigma_D^2 \mathbf C_{40} = \sum_k \theta_k^2 \mathbf K_k
$$

The comparison models add parameters of the same kind: σ_a (1.5 km term), σ_r (ramps), σ_J and σ_T (leg jumps and drift), σ_t (continuous-time term), or α, which multiplies the core part of H Sₐ Hᵀ. Correlation ranges and time scales (1.5 or 40 km, τ) are either profiled on a grid with the σ's refitted at each value (§34.5; `leg_time_correlation.py`) or fitted as one more element of θ.

**The optimisation.** All elements of θ are fitted together, not one at a time:

$$
\hat\theta = \arg\max_{\theta} \mathcal L(\theta)
$$

- **Parameterisation:** each σ is optimised as φ = log σ, which keeps it positive and makes the search scale-free.
- **Optimiser:** Nelder–Mead simplex (`scipy.optimize.minimize`), tolerances 10⁻³ in φ (about 0.1% in σ) and 0.05 in log L. Each model is warm-started from the best model fitted before it.
- **Each evaluation is exact.** H Sₐ Hᵀ is fixed and comes from the saved factors, as G_ref − R_ref. So each evaluation builds G(θ), takes one Cholesky factorisation of the n × n matrix (n = 8,078), and reads off both terms:

$$
\mathbf G = \mathbf L \mathbf L^{\mathsf T}, \qquad \mathbf d^{\mathsf T} \mathbf G^{-1} \mathbf d = \lVert \mathbf L^{-1} \mathbf d \rVert^2, \qquad \log \det \mathbf G = 2 \sum_i \log L_{ii}
$$

**What the optimum means.** At the optimum the derivative with respect to each θ_k vanishes. Since the derivative of G with respect to θ_k is 2θ_k K_k:

$$
\frac{\partial \mathcal L}{\partial \theta_k} = \theta_k \left[ \mathbf d^{\mathsf T} \mathbf G^{-1} \mathbf K_k \mathbf G^{-1} \mathbf d - \mathrm{tr} \left( \mathbf G^{-1} \mathbf K_k \right) \right] = 0
$$

For each error component, the misfit that lands on that component's pattern equals what the model expects it to be. If every term of G were scaled by one common factor, this condition would give reduced χ² = dᵀG⁻¹d / n = 1 exactly. Only R is scaled here, so χ² ≈ 1 rather than exactly 1 (1.002 for M6).

**Precision of the fitted σ's.** The curvature of the log likelihood around the optimum sets how well each σ is determined. The white noise and the 40 km term are sharply pinned: halving or doubling either costs 1,000–3,700 log-likelihood units. The leg-offset σ is only weakly pinned: 7–28 ppb all lie within 15 units of the best fit (`fig_sigma_fit`).

**Comparing error models.** Models are compared on the same d by Δ log L. Parameter counts are penalised with the Bayesian or Akaike information criterion, where k is the number of fitted parameters:

$$
\mathrm{BIC} = k \log n - 2 \mathcal L(\hat\theta), \qquad \mathrm{AIC} = 2k - 2 \mathcal L(\hat\theta)
$$

Table 2 reports Δ BIC relative to M6. A model that changes the background, and so changes d, cannot be compared this way. For that reason the ablation always compares against M6 refitted on the same data.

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
