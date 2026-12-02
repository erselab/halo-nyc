# Table 1 (v2) — What was tested in the HALO–NYC residual investigation

Section numbers refer to `bayes_opt/RESIDUAL_INVESTIGATION.md` (through §35, 2026-12-01). "re-solve" = inversion re-run; "diagnostic" = analysis of saved bundles without re-solving; "marginal likelihood" = closed-form Gaussian likelihood over local events; "from saved factors" = exact re-solve or aggregation from a saved bundle's factors (§34.4). v2 adds §33–34 (prior sensitivity, leg exclusion, information content, R re-tuning) and corrects §5/9 and §26.1.

## Background

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 2.1 | Per-flight lower-envelope plane, fitted only on domain-insensitive receptors | production setting | Baseline background model; fitting on all receptors leaks plume signal into the background (circular) | adopted |
| 2.2–3 | Per-leg additive offsets, GP-smoothed in elapsed time | re-solve, 6 flights | Cleaned banding on 26 Jul #1 and #2; 28 Jul #1/#2, 5 Aug, 9 Aug keep structure | adopted |
| 4.1 | Wind-relative background (krige along downwind distance) | re-solve | Apparent gain was circular (no fit mask); honest version ~0.030 ppm RMS either way | ruled out |
| 4.2 | Continuous per-receptor kriging instead of per-leg constants | diagnostic | ~11–12% RMS gain that plateaus for any length 0.05–10°; residual feature untouched | not adopted |
| 12 | Leg-offset GP over-smoothing (5 Aug, 9 Aug) | diagnostic | Raw ≈ smoothed offsets on every leg; nothing being smoothed away | ruled out |
| 22.2 | Continuous kriging for the 28 Jul #2 Long Island gradient | diagnostic | −25.5% RMS at 5 km, but the gradient is unchanged (gain is elsewhere) | rejected |
| 28 | Drivers of leg offsets (52 legs) | diagnostic | Elapsed time (r = −0.30, p = 0.03) and terrain (r = −0.31, p = 0.03); clock time, altitude, height above ground n.s.; within-leg land/water offset in all 6 flights (p < 0.02) | real effects; not yet modelled |
| 29 | Lidar mixed-layer height vs leg bias | diagnostic | MLH sawtooth tracks land/water; no relation to leg bias (R² ≤ 0.006) | nan |

## Error model & QC

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 1 | Model–data-mismatch magnitude × correlation length (49-run sweep, 1–20 km) | re-solve sweep | >99% of residual variance identical across all settings: residuals are structural, not mis-tuned noise | motivated investigation |
| 14b, 15 | Correlation length of mismatch near landfill/WWTP events (15 events) | marginal likelihood | Half-max ≈ 2.25 km; likelihood rises with length (+7 at 2 km … +30 at 10 km); prior correlation length (0–3 km) inert; §35.2: the preference is the 40 km term, not plume coherence (short-range term fits to 0) | superseded (§35.2) |
| 23 | Mismatch correlation length 1.5 → 2.25 km (single-flight runs) | re-solve, 6 flights | RMS change < 1% on every flight; extreme sector scale factors pulled toward prior | minor |
| 6, 23 | 3σ innovation outlier screening | re-solve, 6 flights | Flags 5/6/3/0/0/0 receptors; RMS −10% on 26 Jul #2 only; open flights untouched | optional; off |
| 24 | Leg-level significance of residuals | diagnostic | 14 of ~52 legs |z| > 3 but receptor-level filter catches almost none; 13 of 26 legs biased before the fit stay biased | explains outlier blind spot |
| 8 | Leg-edge footprint-discontinuity flag (turn-affected releases) | diagnostic + code | Real in ~6–10% of legs; not the cause of the open residuals | available; off |
| 32 | Exclude receptors with > 20% footprint water fraction | re-solve, 6 flights | RMS −22% on 28 Jul #2; within ±6% on the other flights (5 Aug slightly worse after losing 49% of receptors); sectors move toward prior | flight-specific; off by default |
| 33.5, 34.1–34.2 | Drop the persistent bad legs (|z| > 5: 8 legs; |z| > 3: 14 legs) | re-solve, 6 flights | Core total unchanged (562, 565 Gg/yr); NYC box 85 → 99–100; χ² 0.47 / 0.44; the dropped legs are the residual tails, the rest of the fit is unchanged (r ≥ 0.998) | real; shifts NYC box |
| 34.3 | Information content of totals and per-leg influence (exact, from saved factors) | from saved factors | NYC box variance −72% (149 ± 15 → 85 ± 8); core "other" 0%; 5 Aug and 26 Jul #2 each supply 16–20 Gg/yr of the NYC-box decrease | real; NYC-box decrease robust |
| 34.5–34.6 | Re-tune R and the prior-covariance scale by marginal likelihood | from saved factors | Likelihood prefers 20–40 km mismatch and measurement σ 0.005 ppm; χ² = 1 at MDM 0.021 ppm (NYC box 79); NYC box 76–131 over Sa scale 0.1–1.5 | R mis-specified; NYC box depends on Sa scale; open |
| 35.2 | Error structure: jointly solved leg offsets, along-leg ramps, 40 km mismatch (M0–M7) | marginal likelihood, from saved factors | 40 km term dominant (+7,060); leg offsets add +381, 0 biased legs; ramps absorb flux gradients (16% kept); free α runs away; M6: NYC box 84.5 ± 8.2 | adopted (M6) |

## Transport

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 7 | Footprint resolution at the 26 Jul #1 hotspot/dip | diagnostic | Modeled enhancement flat where observations are sharp; footprints of nearby receptors still distinct (cosine ≈ 0.02) | plausible; partial |
| 13 | Along-track autocorrelation, modeled vs observed | diagnostic | Modeled plumes too smooth on 5 Aug (strong) and 9 Aug (weak); other flights not | 5 Aug, 9 Aug |
| 17 | Footprint similarity vs distance and time | diagnostic | Distance dominates; footprints stationary in time | context |
| 18 | Single footprint rotation (wind-direction error, ±30°) | marginal likelihood | Best gain +0.15 log-lik, symmetric, no interior optimum (~200× smaller than R correlation length) | ruled out |
| 20 | Footprint shape: decay length, plume-restricted ACF, footprint coarsening | diagnostic | 9 Aug footprints broadest (19.6 km vs 7.9–12.9) and ACF signature sharpens → explained; 5 Aug not explained by footprint shape | 9 Aug explained; 5 Aug open |
| 29.4, 30 | HRRR boundary-layer height vs HALO lidar | diagnostic | No systematic bias overall; land/water split; SW–NE gradient; 9 Aug HRRR 318 m too deep; footprint water fraction best predictor (r = −0.30) | real; motivates §32 |
| 31 | HRRR 10 m wind vs leg bias | diagnostic | No leg-level relation; 5 Aug has uniquely light, erratic winds | lead for 5 Aug |
| 19 | Single-flight vs six-flight joint fit | re-solve, 6 flights | Residuals identical (r = 0.995–1.000); single-flight landfill scale factors fall on both sides of the prior (0.90–1.21) | ruled out as cause |

## Prior & state

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 5, 9 | Prior-shape diagnostic (dipoles, prior mass under residual clusters) | diagnostic | 26 Jul #1 hotspot = natural-gas misallocation (explained); 28 Jul broad gradients exceed 5 km correlation reach; §33.1 correction: no residual cluster sits on zero prior mass (0.2–19× median density) | partly explained |
| 10 | Buffer region as source of bias | diagnostic (3 checks) | No proximity, correlation or map signal | ruled out |
| 11 | Prior-variance artefact from splitting density across sectors | diagnostic | Real mechanism; fits 5 Aug and one 9 Aug cluster only | partial |
| 22.3 | Wider natural-gas prior correlation (up to 150 km) for 28 Jul #2 | marginal likelihood | +1.35 log-lik at 150 km: negligible | ruled out |
| 26.1, 33.2 | Alternative prior inventories (EDGAR, EPA) | re-solve, 6 flights | Same fit under all three priors (χ² 0.757; residual pattern r ≥ 0.994; same significant legs); core total follows the prior (M3T 561 ± 17, EDGAR 424 ± 4, EPA 408 ± 4 Gg/yr); NYC box 85 / 73 / 64 | missing prior source ruled out; total prior-driven |
| 33.3 | Spatially correlated prior on every category (5 km, 20 km) | re-solve, 6 flights | Same fit (χ² 0.757 / 0.755 / 0.745); at 20 km natural gas halves (scale 0.51) and the NYC box drops from 85 to 40 Gg/yr | NYC box not determined |
| 33.4 | Domain-wide category scale factors (exact preview from saved factors) | from saved factors | Natural gas −0.96 ± 0.26 at prior σ 0.5; landfill and other inflate: the scalars absorb background/transport structure | do not use; ruled out |

## Point sources

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 14a | Single-cell amplification at 11 events (5 Aug) | regularized 1-parameter fit | Posterior shift < 0.5σ in all events; one ~1 km cell too weak (≈1e-4 ppm per unit scale) | underpowered |
| 16 | M3T landfill/wastewater method variants (11 rasters) | diagnostic | 14 of 15 events: spread 3% (median) of gap; one 28 Jul #1 event 4.9× gap (one facility, 36× method disagreement) | one specific case |
| 21 | Prior coverage audit of real facilities | diagnostic | 10 of 66 landfills missing (stopped-reporting rule); 1,362 of 1,363 WWTPs present | real gap |
| 22.1 | Re-add Blydenburgh Rd and Smithtown landfills (28 Jul #2) | regularized fit | Within 0.7σ of zero; residual is a 50 km gradient, not a plume | not supported |
| 35.1 | Residual blobs (111; 16 plume-like) vs named facilities and inventory hot cells, incl. ±30° / ±25% footprint perturbation | footprint attribution | Blobs 0.03–0.06 ppm vs ≤ 0.012 ppm from all in-kernel sources; half are negative | ruled out |

## Not yet tested

| § | What was tested | How | Result | Status |
|---|---|---|---|---|
| 25–26 | Errors in the raw XCH₄ retrieval (QA flags, other channels) | — | Only indirect checks so far (§28–31) | open |
