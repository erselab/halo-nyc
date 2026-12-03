# Table 1 (highlights, v2) — what was tested to explain the residuals

Abbreviated from `TESTS_TABLE_v2.md` (40 tests, through RESIDUAL_INVESTIGATION.md §35). v2 adds the §33–34 prior-sensitivity and leg-exclusion results and the §35 point-source and error-structure results.

| Test | Key result | Verdict |
|---|---|---|
| Error-model tuning sweep (49 runs) | >99% of residual variance unchanged across all settings: residuals are structural, not noise | Motivation |
| Per-leg background offsets | Cleaned up residual banding on both 26 Jul flights | Adopted |
| Alternative background models (wind-relative, continuous kriging) | Some RMS gain, but the large-scale residual gradients are untouched | Ruled out |
| 3σ outlier screening | Flags 14 receptors, none on 28 Jul #2, 5 Aug or 9 Aug; RMS −10% on 26 Jul #2 only | Minor |
| Model–data mismatch structure (likelihood, from saved factors) | Errors coherent over ~40 km plus per-leg offsets; no plume-scale term; per-leg ramps absorb flux signal | Adopted |
| Exclude water-affected footprints (> 20%) | RMS −22% on 28 Jul #2; little effect on other flights | Flight-specific |
| Footprint rotation (wind-direction error, ±30°) | Negligible likelihood gain, no preferred direction | Ruled out |
| Footprint resolution & boundary-layer depth | Explains 9 Aug: broadest footprints, HRRR mixing layer 318 m too deep | Explains 9 Aug |
| Joint vs single-flight fitting; buffer region | Residuals unchanged (r ≥ 0.995); no buffer effect | Ruled out |
| Prior coverage of real facilities | 10 of 66 landfills missing from M3T; re-adding nearby ones not supported by the data | Real gap, not the cause |
| Residual hot spots vs inventory point sources (111 blobs) | Blobs are 10–70× what any facility could produce through the footprints; half are negative | Ruled out |
| Alternative prior inventories (EDGAR, EPA) | Same fit and residuals under every prior; core total follows the prior (408–561 Gg yr⁻¹) | Not the cause; total prior-driven |
| Drop the 8 persistent bad legs (|z| > 5) | They are the residual tails; core total unchanged, NYC box 85 → 99 Gg yr⁻¹ | Shifts NYC box |
| Prior correlation length, covariance scale; R re-tuned by likelihood | NYC box below the M3T prior (149) in every test, but spans 40–131 Gg yr⁻¹ | NYC box not determined |
| Residuals on 28 Jul #1, 28 Jul #2, 5 Aug; raw XCH₄ retrieval errors | Broad gradients and leg-to-leg banding remain after every test | Open |
