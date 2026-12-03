"""Fig 1 - posterior/prior scale factors by sector (flux results).

Inputs: reference variant -- none read from disk; values transcribed from
bayes_opt/RESIDUAL_INVESTIGATION.md (section numbers next to each constant).
--variant ct (default) -- (a) joint scale factors under the best-fitting error model, a
continuous error in flight time (bayes_opt/figures/m6/scale_factors_time.csv,
bayes_opt/scripts/time_error_sectors.py; §38.4); (b) the reference error model, M6
(scale_factors_m6.csv) and the continuous-time model. Single-flight ranges stay those of
the reference R (§19).
Output: fig1_flux_scale_factors[_reference].png/.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import COL, apply_figure_style, outdir_from_args, panel_letter, save

# §19 / §32.2: six-flight joint inversion, reference run (M3T prior, leg offsets on)
JOINT = {"natural_gas": .857, "landfill": 1.055, "wastewater": .482, "other": 1.000, "total": .907}
# §19: range of the six single-flight inversions (not documented for the total)
SINGLE = {"natural_gas": (.902, 1.002), "landfill": (.898, 1.211), "wastewater": (.507, .975),
          "other": (1.0, 1.0)}
# §19: 9 Aug alone
F809 = {"natural_gas": 1.002, "landfill": .978, "wastewater": .975}
# §32.2: water-affected footprints (>20% water) excluded, two obs-error correlation lengths
CFG = {"Baseline (L$_{obs}$ = 1.5 km)": JOINT,
       "Water-affected excluded, 1.5 km": {"natural_gas": .896, "landfill": .983, "wastewater": .585,
                                           "other": 1.0, "total": .917},
       "Water-affected excluded, 2.25 km": {"natural_gas": .909, "landfill": .985, "wastewater": .611,
                                            "other": 1.0, "total": .924}}
CATS = ["natural_gas", "landfill", "wastewater", "other", "total"]
LAB = {"natural_gas": "Natural gas", "landfill": "Landfill", "wastewater": "Wastewater",
       "other": "Other", "total": "Total"}


def m6_inputs():
    import pandas as pd
    t = pd.read_csv(_common.M6DATA / "scale_factors_m6.csv")
    v = {k: dict(zip(g.category, g.scale)) for k, g in t.groupby("config")}
    if _common.variant() == "m6":
        return v["M6"], {"Reference error model (1.5 km)": v["reference"], "M6 error model": v["M6"],
                         "M6, water-affected excluded": v["M6, water > 20% excluded"]}
    tt = pd.read_csv(_common.M6DATA / "scale_factors_time.csv")
    tt = tt[(tt.region == "core") & (tt.config == "continuous-time error")]
    ct = dict(zip(tt.category, tt.scale))
    cfg = {"Reference error model (1.5 km)": v["reference"], "M6 (leg offsets + 40 km)": v["M6"],
           "Continuous-time error (best fit)": ct}
    return ct, cfg


def main():
    global JOINT, CFG
    out = outdir_from_args(__doc__)
    m6 = _common.variant() in ("m6", "ct")
    ct = _common.variant() == "ct"
    if m6:
        JOINT, CFG = m6_inputs()
    apply_figure_style(sizes=(9, 8, 7))
    foc = "#1b1b1b"
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True, gridspec_kw=dict(wspace=0.06))
    y = np.arange(len(CATS))[::-1]
    for yi, c in zip(y, CATS):
        if c in SINGLE:
            lo, hi = SINGLE[c]
            a.plot([lo, hi], [yi, yi], color="#9a9a9a", lw=5, solid_capstyle="round", zorder=1)
        if c in F809:
            a.plot(F809[c], yi, marker="|", ms=10, mew=1.5, color=COL["20230809"], zorder=2)
        a.plot(JOINT[c], yi, "o", color=foc, ms=6, zorder=3)
        a.text(JOINT[c], yi + 0.28, f"{JOINT[c]:.2f}", ha="center", fontsize=7)
    for ax in (a, b):
        ax.axvline(1, color="0.6", lw=0.8, ls="--", zorder=0)
    a.set_yticks(y)
    a.set_yticklabels([LAB[c] for c in CATS])
    a.set_xlabel("Posterior / prior emission (scale factor)")
    a.set_title("Best-fitting error model: wastewater −52%,\nnatural gas and landfill −12%" if ct else
                "Joint fit (M6 error model) lowers wastewater,\nnatural gas and landfill" if m6 else
                "Joint fit lowers wastewater and natural gas;\nflights disagree in direction on landfill",
                loc="left", fontsize=8)
    a.plot([], [], "o", color=foc, label="Six-flight joint inversion" + (" (continuous-time error)" if ct else " (M6)" if m6 else ""))
    a.plot([], [], color="#9a9a9a", lw=5,
           label="Range of single-flight inversions" + (" (reference R)" if m6 else ""))
    a.plot([], [], "|", color=COL["20230809"], ms=10, mew=1.5, label="9 Aug alone (weak sensitivity)")
    a.text(1.0, y[0] + 0.55, "prior", ha="center", fontsize=7, color="0.4")
    mk = ["o", "s", "D"]
    cc = [foc, "#0072B2", "#56B4E9"]
    for k, (name, v) in enumerate(CFG.items()):
        b.plot([v[c] for c in CATS], y + (k - 1) * 0.22, mk[k], color=cc[k], ms=5, ls="none", label=name)
    b.set_xlabel("Posterior / prior emission (scale factor)")
    b.set_title("The sector split is the same under M6 and\nthe best-fitting continuous-time error model"
                if ct else "The M6 error model lowers landfill; excluding\nwater-affected footprints changes little under M6"
                if m6 else "Excluding water-affected footprints moves every\nadjusted sector toward the prior",
                loc="left", fontsize=8)
    for ax in (a, b):
        ax.set_xlim(0.42, 1.27)
        ax.set_ylim(-0.5, 4.75)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.2), fontsize=7, ncol=1)
    panel_letter(a, "a")
    panel_letter(b, "b")
    fig.subplots_adjust(left=0.11, right=0.99, bottom=0.33, top=0.88)
    save(fig, out, "fig1_flux_scale_factors")


if __name__ == "__main__":
    main()
