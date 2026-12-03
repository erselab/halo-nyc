# Table 1 (highlights) — what was tested to explain the residuals

Abbreviated from `TESTS_TABLE.md` (33 tests); sources are the RESIDUAL_INVESTIGATION.md sections listed there.

| Test | Key result | Verdict |
|---|---|---|
| Error-model tuning sweep (49 runs) | >99% of residual variance unchanged across all settings: residuals are structural, not noise | Motivation |
| Per-leg background offsets | Cleaned up residual banding on both 26 Jul flights | Adopted |
| Alternative background models (wind-relative, continuous kriging) | Some RMS gain, but the large-scale residual gradients are untouched | Ruled out |
| 3σ outlier screening | Flags 14 receptors, none on 28 Jul #2, 5 Aug or 9 Aug; RMS −10% on 26 Jul #2 only | Minor |
| Longer model-mismatch correlation near point sources | Plumes cohere over ~2.25 km; likelihood favours > 1.5 km | Supported |
| Exclude water-affected footprints (> 20%) | RMS −22% on 28 Jul #2; little effect on other flights | Flight-specific |
| Footprint rotation (wind-direction error, ±30°) | Negligible likelihood gain, no preferred direction | Ruled out |
| Footprint resolution & boundary-layer depth | Explains 9 Aug: broadest footprints, HRRR mixing layer 318 m too deep | Explains 9 Aug |
| Joint vs single-flight fitting; buffer; prior correlation lengths | Residuals unchanged (r ≥ 0.995); no buffer or correlation-length effect | Ruled out |
| Prior coverage of real facilities | 10 of 66 landfills missing from M3T; re-adding nearby ones not supported by the data | Real gap, not the cause |
| Alternative prior inventories (EDGAR, EPA, Pitt et al. 2024) | Prior totals differ ×1.6 overall, ×3–4 by sector; inversions not yet run | Open |
| Residuals on 28 Jul #1, 28 Jul #2, 5 Aug; raw XCH₄ retrieval errors | Broad gradients and leg-to-leg banding remain after every test | Open |
