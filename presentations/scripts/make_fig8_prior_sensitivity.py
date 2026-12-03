"""Fig 8 - prior sensitivity of the posterior (RESIDUAL_INVESTIGATION.md §33-34).

Inputs (bayes_opt/figures/):
  inventory_comparison/totals.csv, inventory_comparison/region_totals.csv   (§33.2)
  prior_correlation/region_totals.csv                                       (§33.3)
  exclude_legs/region_totals.csv                                            (§33.5)
  exclude_legs/mdm_retune.csv      (§34.5; chi2 = 1 rows interpolated between grid points)
  exclude_legs/mdm_sa_scale.csv    (§34.5; maximum-likelihood row for each Sa scale alpha)
  --variant m6 redoes every row under the M6 error model (§35.2), from
  m6/prior_sensitivity_m6.csv (bayes_opt/scripts/m6_prior_sensitivity.py): inventories,
  prior correlation length, prior scale α = 0.1-16 (core emissions) and EDGAR/EPA with M3T-matched prior σ;
  panel a's core totals too. The bad-leg rows are left out: M6 flags no biased legs.
  --variant ct (default) does the same under the best-fitting continuous-time error model,
  from ct/prior_sensitivity_ct.csv (bayes_opt/scripts/export_ct_results.py priors).
  --variant reference: the original rows above, under the reference error model.
Outputs: fig8_prior_sensitivity[_m6|_reference].png/.pdf, nyc_box_sensitivity[_m6|_reference].csv
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import FIGDATA, apply_figure_style, outdir_from_args, panel_letter, save

M3T_NYC_PRIOR = 149.069      # M3T prior, NYC box (Gg/yr); inventory_comparison/region_totals.csv
POST, PRI = "#0072B2", "0.35"


def nyc_box_table_m6():
    """Every Fig 8 row under the M6 error model, or under the continuous-time model (--variant ct)."""
    t = pd.read_csv(_common.CTDATA / "prior_sensitivity_ct.csv" if _common.variant() == "ct"
                    else _common.M6DATA / "prior_sensitivity_m6.csv")
    t = t.drop_duplicates(subset=["group", "test"])
    # M6 flags no biased legs, so the reference run's leg-exclusion test does not apply
    # (its values stay in the CSV)
    t = t[~t.group.str.startswith("Excluding")]
    order = ["Prior inventory", "Prior correlation length",
             "Matched prior uncertainty (core-total σ as M3T)", "Excluding the reference run's bad legs",
             "Prior-covariance scale α (core emissions)"]
    t["g"] = t.group.map({g: i for i, g in enumerate(order)})
    t = t.sort_values("g", kind="stable")
    t["group"] = t.group.map({"Prior inventory": "Prior inventory",
                              "Prior correlation length": "Prior correlation length",
                              "Matched prior uncertainty (core-total σ as M3T)": "Prior σ matched to M3T",
                              "Excluding the reference run's bad legs": "Reference run's bad legs dropped",
                              "Prior-covariance scale α (core emissions)": "Prior scale α (core)"})
    return pd.DataFrame(dict(test_group=t.group, test=t.test, nyc_box_prior_GgYr=t.prior_nyc,
                             nyc_box_posterior_GgYr=t.nyc, nyc_box_posterior_sd_GgYr=t.nyc_sd)), t


def nyc_box_table():
    if _common.variant() in ("m6", "ct"):
        return nyc_box_table_m6()[0]
    m = pd.read_csv(FIGDATA / "exclude_legs/mdm_retune.csv")
    sa = pd.read_csv(FIGDATA / "exclude_legs/mdm_sa_scale.csv")

    def at_chi1(sub):
        d = m[(m.subset == sub) & (m.corr_km == 1.5)].sort_values("mdm_stddev")
        c = d.reduced_chi2.values
        i = np.where((c[:-1] >= 1) & (c[1:] < 1))[0][0]
        w = (c[i] - 1) / (c[i] - c[i + 1])
        return tuple(d[k].values[i] + w * (d[k].values[i + 1] - d[k].values[i])
                     for k in ("mean:nyc_box:total", "sd:nyc_box:total"))

    def grid(sub, mdm):
        r = m[(m.subset == sub) & (m.corr_km == 1.5) & np.isclose(m.mdm_stddev, mdm)].iloc[0]
        return r["mean:nyc_box:total"], r["sd:nyc_box:total"]

    def nyc(path):
        t = pd.read_csv(FIGDATA / path)
        return t[(t.region == "nyc_box") & (t.category == "total")].set_index("bundle")
    inv, pc, ex = (nyc("inventory_comparison/region_totals.csv"), nyc("prior_correlation/region_totals.csv"),
                   nyc("exclude_legs/region_totals.csv"))
    best = sa.loc[sa.groupby(["subset", "alpha_Sa"]).ll.idxmax()]
    P = M3T_NYC_PRIOR
    rows = [("Prior inventory", "M3T (reference run)", P, *grid("all legs", 0.025)),
            ("Prior inventory", "EDGAR", inv.loc["edgar", "prior"], inv.loc["edgar", "posterior"], np.nan),
            ("Prior inventory", "EPA (GEPA)", inv.loc["epa", "prior"], inv.loc["epa", "posterior"], np.nan),
            ("Prior correlation length (all categories)", "5 km", P, pc.loc["m3t_corr5", "posterior"], np.nan),
            ("Prior correlation length (all categories)", "20 km", P, pc.loc["m3t_corr20", "posterior"], np.nan),
            ("Excluding persistent bad legs", "drop |z| > 5 (8 legs)", P, *grid("drop |z|>5", 0.025)),
            ("Excluding persistent bad legs", "drop |z| > 3 (14 legs)", P, ex.loc["ex_z3", "posterior"], np.nan)]
    for sub, lab in [("all legs", "all legs"), ("drop |z|>5", "drop |z| > 5")]:
        rows.append(("Model–data mismatch re-tuned to χ² = 1", lab, P, *at_chi1(sub)))
    for _, r in best[best.subset == "all legs"].iterrows():
        rows.append(("Prior-covariance scale α (best-fit R, all legs)", f"α = {r.alpha_Sa:g}", P,
                     r["mean:nyc_box:total"], r["sd:nyc_box:total"]))
    return pd.DataFrame(rows, columns=["test_group", "test", "nyc_box_prior_GgYr", "nyc_box_posterior_GgYr",
                                       "nyc_box_posterior_sd_GgYr"])


def main():
    out = outdir_from_args(__doc__)
    T = nyc_box_table()
    csvname = "nyc_box_sensitivity" + ("" if _common.variant() == "ct" else "_" + _common.variant()) + ".csv"
    T.round(2).to_csv(out / csvname, index=False)
    apply_figure_style(sizes=(13, 11.5, 10.5))
    tot = pd.read_csv(FIGDATA / "inventory_comparison/totals.csv")
    tot = tot[(tot.category == "total") & (tot.bundle != "m3t_ref")].set_index("bundle")
    if _common.variant() in ("m6", "ct"):                 # core totals under M6 / CT
        t6 = nyc_box_table_m6()[1].set_index("test")
        tot = pd.DataFrame({b: dict(prior=t6.loc[k, "prior_core"], posterior=t6.loc[k, "core"], post_sd=t6.loc[k, "core_sd"])
                            for b, k in (("m3t", "M3T"), ("edgar", "EDGAR"), ("epa", "EPA (GEPA)"))}).T
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 2.3], wspace=0.55, left=0.07, right=0.98, top=0.88, bottom=0.1)
    # (a) core totals by prior inventory
    ax = fig.add_subplot(gs[0])
    names = {"m3t": "M3T", "edgar": "EDGAR", "epa": "EPA\n(GEPA)"}
    for i, b in enumerate(["m3t", "edgar", "epa"]):
        p, q, s = tot.loc[b, ["prior", "posterior", "post_sd"]]
        ax.plot(i - 0.12, p, "o", mfc="white", mec=PRI, ms=10, mew=1.8, zorder=3)
        ax.errorbar(i + 0.12, q, yerr=s, fmt="o", color=POST, ms=10, capsize=5, lw=2, zorder=3)
        ax.annotate("", xy=(i + 0.08, q), xytext=(i - 0.08, p), arrowprops=dict(arrowstyle="->", color="0.6", lw=1.2))
        ax.text(i + 0.22, q, f"{q:.0f} ± {s:.0f}", va="center", fontsize=10.5, color=POST)
    ax.set_xticks(range(3), [names[b] for b in ["m3t", "edgar", "epa"]])
    ax.set_xlim(-0.5, 2.8)
    ax.set_ylim(350, 660)
    ax.set_ylabel("Core-domain CH$_4$ emissions (Gg yr$^{-1}$)")
    ax.set_title("Core total follows the prior;\n±1σ intervals do not overlap", loc="left")
    ax.plot([], [], "o", mfc="white", mec=PRI, mew=1.8, ms=9, label="prior")
    ax.errorbar([], [], yerr=[], fmt="o", color=POST, label="posterior ±1σ")
    ax.legend(loc="upper right", frameon=False)
    panel_letter(ax, "a")
    # (b) NYC box across all tests
    ax = fig.add_subplot(gs[1])
    y, yt, yl, gy = 0, [], [], []
    for g, d in T.groupby("test_group", sort=False):
        gy.append((y, g))
        y += 0.8
        for _, r in d.iterrows():
            sd = r.nyc_box_posterior_sd_GgYr
            if not np.isclose(r.nyc_box_prior_GgYr, M3T_NYC_PRIOR):
                ax.plot(r.nyc_box_prior_GgYr, y, "o", mfc="white", mec=PRI, ms=9, mew=1.8, zorder=3)
            ref = r.test == "M3T (reference run)" or (_common.variant() in ("m6", "ct") and r.test == "M3T")
            ax.errorbar(r.nyc_box_posterior_GgYr, y, xerr=None if np.isnan(sd) else sd, fmt="D" if ref else "o",
                        color=POST, ms=10 if ref else 8, capsize=4, lw=1.8, zorder=4)
            nudge = 0                                                    # clear the prior marker
            if not np.isclose(r.nyc_box_prior_GgYr, M3T_NYC_PRIOR):
                lab_x = r.nyc_box_posterior_GgYr + (0 if np.isnan(sd) else sd) + 2.5
                if abs(lab_x - r.nyc_box_prior_GgYr) < 6:
                    nudge = r.nyc_box_prior_GgYr + 3 - lab_x
            ax.text(r.nyc_box_posterior_GgYr + (0 if np.isnan(sd) else sd) + 2.5 + nudge, y,
                    f"{r.nyc_box_posterior_GgYr:.0f}", va="center", fontsize=10.5, color=POST)
            yt.append(y)
            yl.append(r.test)
            y += 1
        y += 0.4
    tr = mpl.transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for yy, g in gy:
        ax.text(-0.01, yy, g, transform=tr, ha="right", va="center", fontsize=11.5, fontweight="bold")
    ax.axvline(M3T_NYC_PRIOR, color=PRI, ls="--", lw=1.5)
    ax.text(148, -0.9, f"M3T prior {M3T_NYC_PRIOR:.0f}", ha="right", va="center", fontsize=10.5, color=PRI)
    lo, hi = T.nyc_box_posterior_GgYr.min(), T.nyc_box_posterior_GgYr.max()
    ax.axvspan(lo, hi, color=POST, alpha=0.06, zorder=0)
    ax.set_yticks(yt, yl)
    ax.set_ylim(y - 0.6, -1.5)
    ax.set_xlim(25 if lo > 30 else -5, 165)
    ax.set_xlabel("NYC-box CH$_4$ emissions, posterior (Gg yr$^{-1}$)")
    ax.set_title(f"NYC box is below the M3T prior in every test, but spans {lo:.0f}–{hi:.0f} Gg yr$^{{-1}}$",
                 loc="left")
    ax.plot([], [], "D", color=POST, ms=9,
            label={"m6": "M3T prior, M6 (control)", "ct": "M3T prior, continuous-time error"}.get(
                _common.variant(), "reference run"))
    ax.plot([], [], "o", mfc="white", mec=PRI, mew=1.8, ms=9, label="prior (EDGAR, EPA rows)")
    if _common.variant() == "ct":
        fig.text(0.07, 0.0, "All rows under the best-fitting error model (white noise + continuous error in flight time, "
                 "τ ≈ 9 min + 40 km mismatch; plane-only background); exact re-solves from saved factors.\n"
                 "Control prior correlation: natural gas 5 km, other sectors independent.", fontsize=9.5, color="0.4")
    elif _common.variant() == "m6":
        fig.text(0.07, 0.0, "All rows under the M6 error model (white noise + per-leg offsets + 40 km mismatch); "
                 "exact re-solves from the control's saved factors. M6 flags no biased legs, "
                 "so the leg-exclusion test is not shown.\nControl prior correlation: natural gas 5 km, other sectors independent.", fontsize=9.5, color="0.4")
    ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0.0, 1.0))
    panel_letter(ax, "b")
    save(fig, out, "fig8_prior_sensitivity")
    print("wrote", out / csvname)


if __name__ == "__main__":
    main()
