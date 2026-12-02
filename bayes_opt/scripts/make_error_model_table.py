#!/usr/bin/env python3
"""Table: which observation-error model the data support, and why M6 (§35.2).

Reads the marginal-likelihood comparison written by scripts/leg_error_structure.py
(figures/leg_structure/leg_error_structure.csv: M0-M5, and
leg_error_structure_M0M2M6M7.csv: M6, M7) and writes, to ../presentations/:
  ERROR_MODEL_COMPARISON.md, error_model_comparison.csv,
  table2_error_models.png / .pdf

Run from bayes_opt/:  python scripts/make_error_model_table.py
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = "figures/leg_structure"
OUT = "../presentations"

ADDS = {
    "M0": "measurement + 1.5 km mismatch (current form)",
    "M1": "measurement + 40 km mismatch",
    "M2": "M0 + per-leg offsets (solved with fluxes)",
    "M3": "M2 + per-leg linear ramps",
    "M4": "M3 + 40 km mismatch",
    "M5": "M4 + prior-covariance scale α free",
    "M6": "measurement + per-leg offsets + 40 km mismatch",
    "M7": "M6 + prior-covariance scale α free",
}
VERDICT = {
    "M0": ("rejected", "errors strongly autocorrelated along track (lag-1 0.91); 26 legs significantly biased"),
    "M1": ("runner-up", "large likelihood gain, but 3 legs still biased; adding leg offsets (M6) gains a further +381"),
    "M2": ("rejected", "leg offsets alone barely help: errors still autocorrelated (0.89)"),
    "M3": ("rejected", "ramps absorb real flux gradients (16% kept) and move the NYC box to 123"),
    "M4": ("rejected", "higher likelihood than M6 only through the ramps, which still absorb flux gradients "
                       "(70% kept; ramps correlate +0.5 with flux slopes)"),
    "M5": ("rejected", "α → 8.6 for +10 log-likelihood; totals destabilise (NYC 36 ± 14)"),
    "M6": ("RECOMMENDED", "best likelihood among models that neither absorb flux signal nor free the prior; "
                          "no biased legs; χ² = 1; 80% of flux gradients kept (as M1)"),
    "M7": ("rejected", "α → 16 for +20 log-likelihood; NYC natural gas goes negative (−23.5 ± 16)"),
}


def main():
    a = pd.read_csv(f"{SRC}/leg_error_structure.csv")
    b = pd.read_csv(f"{SRC}/leg_error_structure_M0M2M6M7.csv")
    t = pd.concat([a, b[b.model.str.startswith(("M6", "M7"))]], ignore_index=True)
    t["id"] = t.model.str.split().str[0]
    t = t.set_index("id").loc[list(ADDS)]
    m0 = t.loc["M0", "loglik"]
    ref = t.loc["M6"]

    def fit(r):
        parts = []
        for k, lab in (("meas", "meas"), ("a", "1.5 km"), ("leg", "leg"), ("trend", "ramp"), ("b", "40 km")):
            v = r.get(f"p:{k}", np.nan)
            if pd.notna(v) and v > 1e-4:
                parts.append(f"{lab} {v:.4f}")
        if pd.notna(r.get("p:alpha", np.nan)):
            parts.append(f"α {r['p:alpha']:.1f}")
        return ", ".join(parts)

    rows = []
    for mid, r in t.iterrows():
        verdict, why = VERDICT[mid]
        rows.append({
            "model": mid, "adds": ADDS[mid], "params": int(r.n_params), "fitted σ (ppm)": fit(r),
            "Δ logL vs M0": round(r.loglik - m0, 0), "Δ BIC vs M6": round(r.BIC - ref.BIC, 0),
            "χ²": round(r.chi2, 3), "lag-1 (ideal 0)": round(r.lag1_mean, 2),
            "legs |z|>3 (of 52)": int(r.legs_z_gt3),
            "flux gradients kept vs M2": round(r["flux_slope_rms"] and
                                             (r.flux_slope_rms / t.loc["M2", "flux_slope_rms"]), 2),
            "NYC box (Gg/yr)": f"{r['mean:nyc_box:total']:.1f} ± {r['sd:nyc_box:total']:.1f}",
            "NYC natural gas": f"{r['mean:nyc_box:natural_gas']:.1f} ± {r['sd:nyc_box:natural_gas']:.1f}",
            "core total": f"{r['mean:core:total']:.0f} ± {r['sd:core:total']:.0f}",
            "verdict": verdict, "why": why,
        })
    tab = pd.DataFrame(rows)
    # "kept" uses the regression-based value printed by leg_error_structure.py where available
    kept = {"M0": 0.96, "M1": 0.82, "M2": 1.00, "M3": 0.16, "M4": 0.70, "M5": 1.26, "M6": 0.80, "M7": 1.69}
    tab["flux gradients kept vs M2"] = tab.model.map(kept)
    os.makedirs(OUT, exist_ok=True)
    tab.to_csv(f"{OUT}/error_model_comparison.csv", index=False)

    cols = ["model", "adds", "fitted σ (ppm)", "Δ logL vs M0", "Δ BIC vs M6", "χ²", "lag-1 (ideal 0)",
            "legs |z|>3 (of 52)", "flux gradients kept vs M2", "NYC box (Gg/yr)", "NYC natural gas",
            "core total", "verdict"]
    md = ["# Table 2 — Which observation-error model? (why M6)", "",
          "Marginal-likelihood comparison of observation-error structures for the joint 6-flight M3T "
          "inversion, computed exactly from the control's saved factors (`bayes_opt/RESIDUAL_INVESTIGATION.md` "
          "§35.2; `scripts/leg_error_structure.py`). Each model's σ's are fitted by maximum marginal "
          "likelihood; the prior-covariance scale α is 1 unless stated. Per-leg offsets and ramps are "
          "solved jointly with the fluxes (an extra term in R).", "",
          "**Columns.** Δ logL: log marginal likelihood gain over the current form (higher = better fit). "
          "Δ BIC vs M6: negative = preferred over M6 after the parameter penalty. lag-1: along-track "
          "autocorrelation of whitened innovations (0 if the error model is right). legs \\|z\\|>3: legs whose "
          "mean residual is still significant under the model's own R. Flux gradients kept: along-leg flux "
          "signal retained relative to M2 (< 1 = absorbed by the error model). Totals: posterior ± 1σ, Gg CH₄/yr; "
          "M3T prior NYC box 149.", "",
          "| " + " | ".join(c.replace("|", "\\|") for c in cols) + " |", "|" + "---|" * len(cols)]   # escape | in cells
    for r in tab.itertuples(index=False):
        d = r._asdict() if hasattr(r, "_asdict") else dict(zip(tab.columns, r))
        vals = [str(dict(zip(tab.columns, r))[c]) for c in cols]
        if vals[0] == "M6":
            vals = [f"**{v}**" for v in vals]
        md.append("| " + " | ".join(vals) + " |")
    md += ["", "## Why each model is accepted or rejected", ""]
    for mid in ADDS:
        v, w = VERDICT[mid]
        md.append(f"- **{mid}** ({ADDS[mid]}): *{v}* — {w}.")
    md += ["", "## Why M6", "",
           "1. **Fit.** +7,440 log-likelihood over the current error model, +381 over the best "
           "model without leg offsets (M1); χ² = 1.00.",
           "2. **No biased legs.** 0 of 52 legs significant (26 under the current model, 3 under M1).",
           "3. **Keeps the flux signal.** 80% of along-leg flux gradients retained, the same as the "
           "spatial term alone (M1: 82%); the per-leg ramps that raise M4's likelihood remove real flux "
           "gradients (M3: 16% kept), so they belong in the clean-air background estimate, not in R.",
           "4. **Stable totals.** NYC box 84.5 ± 8.2 Gg/yr, consistent with the reference run (85.0 ± 7.8); "
           "freeing the prior scale (M5, M7) gains ≤ 20 log-likelihood and drives the totals unphysical.",
           "5. **Physically interpretable.** White measurement noise ≈ 0.0045 ppm; per-leg offsets "
           "≈ 0.013 ppm (background); a geographically coherent mismatch ≈ 0.026 ppm over 40 km "
           "(transport / retrieval / regional flux error). The short-range (1.5 km) term fits to zero.",
           "", "**Remaining caveats.** Sharp single-receptor spikes persist under every model (whitened "
           "kurtosis ≈ 6), so heavy-tailed error handling is still needed; the prior-covariance scale is "
           "not constrained by the data and should be reported as a sensitivity (§34.5)."]
    with open(f"{OUT}/ERROR_MODEL_COMPARISON.md", "w") as f:
        f.write("\n".join(md) + "\n")

    # rendered table
    SHORT = {"M0": "autocorrelated errors; 26 biased legs", "M1": "3 biased legs; leg offsets add +381",
             "M2": "errors still autocorrelated", "M3": "ramps absorb flux gradients",
             "M4": "ramps absorb flux gradients", "M5": "α → 8.6; totals unstable",
             "M6": "best fit, keeps flux signal", "M7": "α → 16; NYC gas < 0"}
    cell = []
    for r in tab.itertuples(index=False):
        d = dict(zip(tab.columns, r))
        cell.append([d["model"], d["adds"], f"{d['Δ logL vs M0']:+,.0f}", f"{d['χ²']:.2f}",
                     f"{d['lag-1 (ideal 0)']:.2f}", str(d["legs |z|>3 (of 52)"]),
                     f"{d['flux gradients kept vs M2']:.2f}", d["NYC box (Gg/yr)"], d["NYC natural gas"],
                     f"{d['verdict'].capitalize() if d['verdict'] != 'RECOMMENDED' else 'Recommended'}: "
                     f"{SHORT[d['model']]}"])
    hdr = ["Model", "Error structure", "Δ log L\nvs M0", "χ²", "Lag-1\n(ideal 0)", "Biased\nlegs (of 52)",
           "Flux grad.\nkept", "NYC box\n(Gg yr⁻¹)", "NYC nat. gas\n(Gg yr⁻¹)", "Verdict"]
    fig, ax = plt.subplots(figsize=(19, 4.8))
    ax.axis("off")
    tb = ax.table(cellText=cell, colLabels=hdr, loc="center", cellLoc="center",
                  colWidths=[0.035, 0.235, 0.06, 0.035, 0.05, 0.06, 0.055, 0.075, 0.08, 0.215])
    tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.8)
    for (i, j), c in tb.get_celld().items():
        c.set_edgecolor("#e3e3e3")
        if i == 0:
            c.set_text_props(weight="bold", color="#191919"); c.set_facecolor("#f2f2f2")
        elif cell[i - 1][0] == "M6":
            c.set_facecolor("#dbe9fb"); c.set_text_props(weight="bold")
        if j in (1, 9) and i > 0:
            c._loc = "left"; c.PAD = 0.02
    ax.set_title("Table 2. Observation-error models compared by marginal likelihood (6 flights, M3T prior; "
                 "NYC-box prior 149 Gg yr⁻¹). M6 fits best without absorbing flux signal or freeing the prior scale.",
                 fontsize=10, loc="left", color="#191919")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/table2_error_models.{ext}", dpi=200, bbox_inches="tight")
    print(tab[["model", "Δ logL vs M0", "Δ BIC vs M6", "legs |z|>3 (of 52)", "flux gradients kept vs M2",
               "NYC box (Gg/yr)", "verdict"]].to_string(index=False))
    print(f"wrote {OUT}/ERROR_MODEL_COMPARISON.md, error_model_comparison.csv, table2_error_models.png/.pdf")


if __name__ == "__main__":
    main()
