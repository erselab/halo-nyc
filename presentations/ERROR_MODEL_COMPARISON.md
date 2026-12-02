# Table 2 — Which observation-error model? (why M6)

Marginal-likelihood comparison of observation-error structures for the joint 6-flight M3T inversion, computed exactly from the control's saved factors (`bayes_opt/RESIDUAL_INVESTIGATION.md` §35.2; `scripts/leg_error_structure.py`). Each model's σ's are fitted by maximum marginal likelihood; the prior-covariance scale α is 1 unless stated. Per-leg offsets and ramps are solved jointly with the fluxes (an extra term in R).

**Columns.** Δ logL: log marginal likelihood gain over the current form (higher = better fit). Δ BIC vs M6: negative = preferred over M6 after the parameter penalty. lag-1: along-track autocorrelation of whitened innovations (0 if the error model is right). legs \|z\|>3: legs whose mean residual is still significant under the model's own R. Flux gradients kept: along-leg flux signal retained relative to M2 (< 1 = absorbed by the error model). Totals: posterior ± 1σ, Gg CH₄/yr; M3T prior NYC box 149.

| model | adds | fitted σ (ppm) | Δ logL vs M0 | Δ BIC vs M6 | χ² | lag-1 (ideal 0) | legs \|z\|>3 (of 52) | flux gradients kept vs M2 | NYC box (Gg/yr) | NYC natural gas | core total | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0 | measurement + 1.5 km mismatch (current form) | meas 0.0041, 1.5 km 0.0229 | 0.0 | 14871.0 | 1.007 | 0.91 | 26 | 0.96 | 78.4 ± 7.2 | 47.2 ± 6.6 | 555 ± 17 | rejected |
| M1 | measurement + 40 km mismatch | meas 0.0043, 40 km 0.0288 | 7060.0 | 752.0 | 1.002 | 0.39 | 3 | 0.82 | 83.7 ± 8.4 | 50.5 ± 6.8 | 546 ± 17 | runner-up |
| M2 | M0 + per-leg offsets (solved with fluxes) | meas 0.0044, 1.5 km 0.0192, leg 0.0147 | 1246.0 | 12388.0 | 1.007 | 0.89 | 1 | 1.0 | 78.6 ± 6.8 | 47.9 ± 6.4 | 567 ± 17 | rejected |
| M3 | M2 + per-leg linear ramps | meas 0.0052, 1.5 km 0.0124, leg 0.0148, ramp 0.0286 | 4119.0 | 6651.0 | 1.004 | 0.81 | 1 | 0.16 | 122.7 ± 5.6 | 65.8 ± 5.9 | 561 ± 16 | rejected |
| M4 | M3 + 40 km mismatch | meas 0.0048, leg 0.0138, ramp 0.0221, 40 km 0.0227 | 7814.0 | -730.0 | 1.002 | 0.32 | 1 | 0.7 | 90.6 ± 8.1 | 52.4 ± 6.7 | 549 ± 17 | rejected |
| M5 | M4 + prior-covariance scale α free | meas 0.0047, leg 0.0138, ramp 0.0221, 40 km 0.0226, α 8.6 | 7824.0 | -742.0 | 1.0 | 0.32 | 1 | 1.26 | 35.9 ± 13.5 | 5.4 ± 13.2 | 477 ± 41 | rejected |
| **M6** | **measurement + per-leg offsets + 40 km mismatch** | **meas 0.0045, leg 0.0132, 40 km 0.0257** | **7440.0** | **0.0** | **1.002** | **0.34** | **0** | **0.8** | **84.5 ± 8.2** | **50.5 ± 6.7** | **545 ± 17** | **RECOMMENDED** |
| M7 | M6 + prior-covariance scale α free | meas 0.0044, leg 0.0133, 40 km 0.0257, α 16.2 | 7460.0 | -31.0 | 1.0 | 0.34 | 0 | 1.69 | 4.0 ± 15.8 | -23.5 ± 15.9 | 451 ± 54 | rejected |

## Why each model is accepted or rejected

- **M0** (measurement + 1.5 km mismatch (current form)): *rejected* — errors strongly autocorrelated along track (lag-1 0.91); 26 legs significantly biased.
- **M1** (measurement + 40 km mismatch): *runner-up* — large likelihood gain, but 3 legs still biased; adding leg offsets (M6) gains a further +381.
- **M2** (M0 + per-leg offsets (solved with fluxes)): *rejected* — leg offsets alone barely help: errors still autocorrelated (0.89).
- **M3** (M2 + per-leg linear ramps): *rejected* — ramps absorb real flux gradients (16% kept) and move the NYC box to 123.
- **M4** (M3 + 40 km mismatch): *rejected* — higher likelihood than M6 only through the ramps, which still absorb flux gradients (70% kept; ramps correlate +0.5 with flux slopes).
- **M5** (M4 + prior-covariance scale α free): *rejected* — α → 8.6 for +10 log-likelihood; totals destabilise (NYC 36 ± 14).
- **M6** (measurement + per-leg offsets + 40 km mismatch): *RECOMMENDED* — best likelihood among models that neither absorb flux signal nor free the prior; no biased legs; χ² = 1; 80% of flux gradients kept (as M1).
- **M7** (M6 + prior-covariance scale α free): *rejected* — α → 16 for +20 log-likelihood; NYC natural gas goes negative (−23.5 ± 16).

## Why M6

1. **Fit.** +7,440 log-likelihood over the current error model, +381 over the best model without leg offsets (M1); χ² = 1.00.
2. **No biased legs.** 0 of 52 legs significant (26 under the current model, 3 under M1).
3. **Keeps the flux signal.** 80% of along-leg flux gradients retained, the same as the spatial term alone (M1: 82%); the per-leg ramps that raise M4's likelihood remove real flux gradients (M3: 16% kept), so they belong in the clean-air background estimate, not in R.
4. **Stable totals.** NYC box 84.5 ± 8.2 Gg/yr, consistent with the reference run (85.0 ± 7.8); freeing the prior scale (M5, M7) gains ≤ 20 log-likelihood and drives the totals unphysical.
5. **Physically interpretable.** White measurement noise ≈ 0.0045 ppm; per-leg offsets ≈ 0.013 ppm (background); a geographically coherent mismatch ≈ 0.026 ppm over 40 km (transport / retrieval / regional flux error). The short-range (1.5 km) term fits to zero.

**Remaining caveats.** Sharp single-receptor spikes persist under every model (whitened kurtosis ≈ 6), so heavy-tailed error handling is still needed; the prior-covariance scale is not constrained by the data and should be reported as a sensitivity (§34.5).
