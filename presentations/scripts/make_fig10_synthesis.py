"""Fig 10 - synthesis: which error sources were tested, and what moves the NYC box.

Summarises Tables 1-2 (RESIDUAL_INVESTIGATION.md §1-37) and the background / broad-term
ablation (presentations/BACKGROUND_ABLATION.md).

Inputs (bayes_opt/figures/):
  m6/priors_m6.csv, m6/partition_m6.csv, m6/robust_m6.csv, m6/offset_sigma_m6.csv     (§35-36)
  background_sensitivity/variants.csv                  216 background variants under M6
  background_sensitivity/nyc_box_by_error_model.csv    reference-R NYC box per background variant
  background_sensitivity/no_broad_terms.csv            broad additive terms removed
  background_sensitivity/leg_time_correlation.csv      time-correlated leg offsets (optional)
  background_sensitivity/receptor_time_correlation.csv continuous-in-time error (optional)
Panels:
  (a) scorecard: error sources (background; retrieval: path length, met x absorption,
      calibration; transport; prior; noise), what tested them, the finding, status.
  (b) NYC-box posterior under each modelling assumption, grouped by whether a leg-scale
      error term is present; the M3T prior and the 216-variant background range marked.
Output: fig10_synthesis.png/.pdf
"""
import textwrap

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import FIGDATA, apply_figure_style, outdir_from_args, panel_letter, save

BS, M6 = FIGDATA / "background_sensitivity", FIGDATA / "m6"
M3T_PRIOR = 149.07
INK, GREY, BLUE, ORANGE, PINK, LIGHT = "#1b1b1b", "#8f8f8f", "#0072B2", "#E69F00", "#CC79A7", "#d9d9d9"
CHIP = {"Handled": (BLUE, "white"), "Ruled out": (GREY, "white"), "Flight-specific": (ORANGE, INK),
        "Key uncertainty": (ORANGE, INK), "Not determined": (PINK, "white"), "Open": (PINK, "white")}

SCORECARD = [
    ("Background", "smooth, domain-wide",
     "216 plane constructions; prior-weighted selection; NYC towers",
     "Absorbed by per-leg offsets: NYC box changes < 2 Gg/yr across all constructions", "Handled"),
    ("Retrieval", "path length / DEM",
     "2 Hz surface elevation vs DEM within 1 km receptors; water-affected footprints",
     "No within-receptor signal (R ≤ 0.06); water matters on 28 Jul #2 only", "Flight-specific"),
    ("Retrieval", "HRRR met × absorption",
     "No met profiles in the HALO files", "Not yet testable", "Open"),
    ("Retrieval", "instrument calibration",
     "Altitude steps at matched locations; leg-to-leg jumps; time-correlated leg offsets",
     "Altitude is a proxy, not a cause; leg-scale jumps are required by the data (Δ log L ≈ 1,400)",
     "Key uncertainty"),
    ("Transport", "wind, mixing layer",
     "Footprint rotation ±30°; mixing-layer depth; error correlation length; tower timing",
     "Direction ruled out; mixing layer explains 9 Aug; mismatch coherent over ~40 km", "Handled"),
    ("Prior", "inventory, uncertainty",
     "EDGAR, EPA; correlation length; covariance scale α",
     "Core total follows the prior; loosening the prior lowers the NYC box", "Not determined"),
    ("Noise", "outliers, point sources",
     "2 Hz outliers; Student-t errors; 111 residual hot spots vs facilities",
     "None drives the result; hot spots 10–70× any facility", "Ruled out"),
]


def scorecard_ct():
    """Scorecard text under the continuous-time (CT) error model (default variant)."""
    sc = [list(r) for r in SCORECARD]
    sc[0][3] = "Absorbed by the leg-scale / sequential error term: NYC box changes < 2 Gg/yr across all constructions"
    sc[3][2] = "Altitude steps at matched locations; leg offsets vs a continuous error in flight time"
    sc[3][3] = ("Altitude is a proxy, not a cause; an error wandering in flight time fits best "
                "(Δ log L +1,633 over leg offsets)")
    return [tuple(r) for r in sc]


def nyc_rows_ct():
    """Panel (b) rows with the continuous-time model as the headline (default variant)."""
    rows = nyc_rows()
    ct = pd.read_csv(FIGDATA / "ct/prior_sensitivity_ct.csv").drop_duplicates(subset=["group", "test"])
    v, sd = dict(zip(ct.test, ct.nyc)), dict(zip(ct.test, ct.nyc_sd))
    out = []
    i_m6 = [k for k, (lab, _) in enumerate(rows) if lab == "Leg-scale error term (M6 family)"][0]
    i_pr = [k for k, (lab, _) in enumerate(rows) if lab == "Prior choices under M6"][0]
    out += rows[:i_m6]
    out.append(("Leg-scale / sequential error term", None))
    out.append(("Continuous-time error (recommended)", (v["M3T"], None, sd["M3T"], "m6")))
    for lab, val in rows[i_m6 + 1:i_pr]:
        if lab.startswith("Continuous-time"):
            continue
        if lab == "M6 (recommended)":
            out.append(("M6: independent leg offsets", (val[0], None, val[2], "pt")))
        else:
            out.append((lab.replace("Time-correlated leg offsets (best fit", "Time-correlated leg offsets (M6-type")
                        if lab.startswith("Time") else f"{lab} (M6)" if not lab.startswith("Time") else lab, val))
    out += [
        ("Prior choices (continuous-time error)", None),
        ("Prior correlation 5 km / 20 km", (v["all sectors 20 km"], v["all sectors 5 km"], None, "pair")),
        ("Prior uncertainty ×2, ×4 (α = 4, 16)", (v["α = 16"], v["α = 4"], None, "pair")),
        ("EDGAR / EPA prior", (v["EPA (GEPA)"], v["EDGAR"], None, "pair")),
        ("EDGAR / EPA with M3T-matched uncertainty", (v["EPA (GEPA), α = 31.7"], v["EDGAR, α = 36.5"], None, "pair")),
    ]
    return out


def nyc_rows():
    pm = pd.read_csv(M6 / "priors_m6.csv").set_index("prior")
    pa = pd.read_csv(M6 / "partition_m6.csv")
    rob = pd.read_csv(M6 / "robust_m6.csv")
    off = pd.read_csv(M6 / "offset_sigma_m6.csv")
    var = pd.read_csv(BS / "variants.csv")
    ref = pd.read_csv(BS / "nyc_box_by_error_model.csv")
    nb = pd.read_csv(BS / "no_broad_terms.csv").set_index("case")
    refv = ref["reference R"].str.split().str[0].astype(float)
    ok = var[(var.chi2 < 1.1)]
    g = lambda p, a: pa[(pa.prior.str.startswith(p)) & np.isclose(pa.alpha, a)].nyc_box.iloc[0]
    allf = nb[nb.index.str.startswith("all off")]
    rows = [
        ("No leg-scale error term", None),
        ("Reference error model, 9 background choices", (refv.min(), refv.max(), None, "range")),
        ("Per-flight offset only", (nb.loc["only c_f kept (no leg term)", "nyc"], None,
                                    nb.loc["only c_f kept (no leg term)", "nyc_sd"], "pt")),
        ("All broad terms removed (L = 20–150 km)", (allf.nyc.min(), allf.nyc.max(), None, "range")),
        ("Leg-scale error term (M6 family)", None),
        ("M6 (recommended)", (pm.loc["M3T (control)", "mean:nyc_box:total"], None,
                              pm.loc["M3T (control)", "sd:nyc_box:total"], "m6")),
        (f"{len(ok)} background constructions", (ok.nyc_box.min(), ok.nyc_box.max(), None, "range")),
        ("Plane-only background, no per-flight offset", (nb.loc["only leg term kept (c_f = 0)", "nyc"], None,
                                                         nb.loc["only leg term kept (c_f = 0)", "nyc_sd"], "pt")),
        ("Per-flight offset pinned (σ = 1 ppb)",
         (off[(off.prior.str.startswith("M3T")) & (off.offset_sd_ppb == 1) & (off.alpha == 1)].nyc.iloc[0],
          None, None, "pt")),
        ("Heavy-tailed errors (Student-t, ν = 3–10)",
         (rob[rob.model.str.contains("Student")]["mean:nyc_box:total"].min(),
          rob[rob.model.str.contains("Student")]["mean:nyc_box:total"].max(), None, "range")),
    ]
    tc = BS / "leg_time_correlation.csv"
    if tc.exists():
        t = pd.read_csv(tc)
        b = t.loc[t.loglik.idxmax()]
        rows.append((f"Time-correlated leg offsets (best fit, Δ log L {b.loglik - nb.loc["M6, plane-only b (refit)", "loglik"]:+,.0f})",
                     (b.nyc, None, b.nyc_sd, "pt")))
    rc = BS / "receptor_time_correlation.csv"
    if rc.exists():                       # continuous-in-time error (§38.4), the best-fitting model
        r = pd.read_csv(rc).set_index("case").loc["time only, τ fitted"]
        dl = r.loglik - nb.loc["M6, plane-only b (refit)", "loglik"]
        rows.append((f"Continuous-time error (best fit, Δ log L {dl:+,.0f})", (r.nyc, None, r.nyc_sd, "pt")))
    rows += [
        ("Prior choices under M6", None),
        ("Prior correlation 5 km / 20 km", (pm.loc["M3T, prior corr. 20 km", "mean:nyc_box:total"],
                                            pm.loc["M3T, prior corr. 5 km", "mean:nyc_box:total"], None, "pair")),
        ("Prior uncertainty ×2, ×4 (α = 4, 16)", (g("M3T", 16.0), g("M3T", 4.0), None, "pair")),
        ("EDGAR / EPA prior", (g("EPA", 1.0), g("EDGAR", 1.0), None, "pair")),
        ("EDGAR / EPA with M3T-matched uncertainty", (g("EPA", 31.7), g("EDGAR", 36.5), None, "pair")),
    ]
    return rows


def scorecard(ax):
    ax.axis("off")
    ax.set_xlim(0, 1)
    cols = [0.0, 0.2, 0.47, 0.84]
    y = 0.0
    for x, h in zip(cols, ["Error source", "Tested by", "Finding", "Status"]):
        ax.text(x, y, h, fontweight="bold", va="top", fontsize=9)
    y += 0.045
    ax.plot([0, 1], [y, y], color=INK, lw=1.0)
    y += 0.012
    rows_sc = scorecard_ct() if _common.variant() == "ct" else SCORECARD
    for i, (src, sub, test, find, status) in enumerate(rows_sc):
        a = [src] + textwrap.wrap(sub, 26)
        b = textwrap.wrap(test, 34)
        c = textwrap.wrap(find, 46)
        n = max(len(a), len(b), len(c))
        h = n * 0.026 + 0.018
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((-0.005, y - 0.004), 1.01, h, fc="#f4f4f4", ec="none", zorder=0))
        ax.text(cols[0], y + 0.004, a[0], va="top", fontweight="bold", fontsize=8.2)
        if len(a) > 1:
            ax.text(cols[0], y + 0.03, "\n".join(a[1:]), va="top", fontsize=7.4, color="#444444", linespacing=1.25)
        ax.text(cols[1], y + 0.004, "\n".join(b), va="top", fontsize=7.6, linespacing=1.25)
        ax.text(cols[2], y + 0.004, "\n".join(c), va="top", fontsize=7.6, linespacing=1.25, color="#2b2b2b")
        fc, tc = CHIP[status]
        ax.text(cols[3] + 0.005, y + 0.008, status, va="top", fontsize=7.6, color=tc,
                bbox=dict(boxstyle="round,pad=0.3,rounding_size=0.2", fc=fc, ec="none"))
        y += h
    ax.plot([0, 1], [y, y], color=INK, lw=0.8)
    ax.set_ylim(y + 0.01, -0.01)


def forest(ax, rows):
    ys, labels, heads = [], [], []
    y = 0
    for lab, v in rows:
        if v is None:
            y += 0.4
            heads.append((y, lab))
            y += 0.85
            continue
        ys.append((y, lab, v))
        y += 1
    n = y
    ok_lo, ok_hi = None, None
    for yy, lab, (a, b, sd, kind) in ys:
        if kind == "range":
            ax.plot([a, b], [yy, yy], color=BLUE if a > 60 and b < 100 else ORANGE, lw=5, solid_capstyle="round",
                    alpha=0.85)
            ax.text(b + 2 if b < 130 else a - 2, yy, f"{a:.0f}–{b:.0f}", va="center", fontsize=7.4,
                    color=INK, ha="left" if b < 130 else "right")
        elif kind == "pair":
            ax.plot([a, b], [yy, yy], color="0.75", lw=1.2, zorder=1)
            ax.plot([a, b], [yy, yy], "o", color=PINK, ms=5.5, zorder=2)
            ax.text(b + 2, yy, f"{a:.0f}, {b:.0f}" if a < b else f"{b:.0f}, {a:.0f}", va="center", fontsize=7.4)
        else:
            col = ORANGE if a > 100 else BLUE
            if sd is not None and np.isfinite(sd):
                ax.errorbar(a, yy, xerr=sd, fmt="none", ecolor=col, elinewidth=1.2, capsize=2.5)
            ax.plot(a, yy, "D" if kind == "m6" else "o", color=col, ms=7 if kind == "m6" else 5.5, zorder=3)
            e = sd if sd is not None and np.isfinite(sd) else 0
            ax.text(a + e + 2 if a + e < 130 else a - e - 2, yy, f"{a:.0f}", va="center", fontsize=7.4,
                    ha="left" if a + e < 130 else "right")
        labels.append((yy, lab))
    ax.set_yticks([yy for yy, _ in labels], [l for _, l in labels], fontsize=7.6)
    for yy, lab in heads:
        ax.text(-0.02, yy, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontweight="bold",
                fontsize=8.4)
    ax.axvline(M3T_PRIOR, color="0.35", ls="--", lw=1)
    ax.text(M3T_PRIOR + 1.5, -0.4, "M3T\nprior\n149", ha="left", va="top", fontsize=7.4, color="0.35")
    ax.set_ylim(n, -0.6)
    ax.set_xlim(0, 168)
    ax.set_xlabel("NYC-box CH₄ emissions, posterior (Gg yr⁻¹)")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7.5))
    fig = plt.figure(figsize=(16.5, 8.6))
    axa = fig.add_axes([0.015, 0.2, 0.5, 0.7])
    axb = fig.add_axes([0.765, 0.2, 0.225, 0.7])
    scorecard(axa)
    forest(axb, nyc_rows_ct() if _common.variant() == "ct" else nyc_rows())
    fig.text(0.015, 0.935, "a", fontweight="bold", fontsize=12)
    fig.text(0.03, 0.935, "What was tested, by error source", fontsize=11)
    fig.text(0.545, 0.935, "b", fontweight="bold", fontsize=12)
    fig.text(0.56, 0.935, "What moves the NYC-box total (posterior, M3T prior unless stated)", fontsize=11)
    msgs_ct = [("Fit", "White noise + an error wandering in flight time + a 40 km mismatch explains the residuals "
                       "(χ² = 1), better than per-leg offsets. No physical explanation tested removes them."),
               ("Robust", "With that error model the NYC box is ≈ 89 Gg yr⁻¹ (85 with per-leg offsets), whatever "
                          "the background construction, outlier handling or per-flight offset."),
               ("Not determined", "≈ 35 Gg yr⁻¹ depends on treating leg-scale / sequential error as error (≈ 120 "
                                  "without); the prior's uncertainty and inventory move it further.")]
    msgs = [("Fit", "White noise + per-leg offsets + a 40 km correlated mismatch explains the residuals (χ² = 1). "
                    "No physical explanation tested removes them."),
            ("Robust", "With that error model the NYC box is ≈ 85 Gg yr⁻¹ whatever the background construction, "
                       "outlier handling or per-flight offset."),
            ("Not determined", "≈ 35 Gg yr⁻¹ depends on treating leg-to-leg jumps as error (≈ 120 without); "
                               "the prior's uncertainty and inventory move it further.")]
    if _common.variant() == "ct":
        msgs = msgs_ct
    x0 = 0.015
    for i, (k, m) in enumerate(msgs):
        fig.text(x0 + i * 0.33, 0.115, f"{i + 1}. {k}", fontweight="bold", fontsize=10, va="top", color=BLUE)
        fig.text(x0 + i * 0.33, 0.08, textwrap.fill(m, 78), fontsize=8.6, va="top", linespacing=1.3)
    fig.text(0.015, 0.006, "All results are exact re-solves from the control inversion's saved factors (M3T prior, "
             "six flights, 8,078 receptors). Details: Tables 1–2, M6_ERROR_MODEL.md, BACKGROUND_ABLATION.md.",
             fontsize=7, color="0.4")
    save(fig, out, "fig10_synthesis")


if __name__ == "__main__":
    main()
