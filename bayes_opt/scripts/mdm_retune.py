#!/usr/bin/env python3
"""Re-tune the model-data mismatch (R) from saved solve factors, no re-run.

G = H Sa Hᵀ + R  is saved (as its Cholesky factor) in factors.npz, and R is
rebuilt exactly as the pipeline builds it (halo_oe.obs_error), so
H Sa Hᵀ = G - R_old. For any new R (mdm_stddev, mdm_correlation_length_km) on
any receptor subset (all, or with the |z|>5 legs excluded):

  G_new          = (H Sa Hᵀ)[k,k] + R_new[k,k]
  reduced χ²     = dᵀ G_new⁻¹ d / n         (cost at the minimum; E = 1 if R, Sa right)
  log marginal L = -½ (dᵀ G⁻¹ d + log|G| + n log 2π)    (the --tune criterion)
  totals         = prior + uᵀ G⁻¹ d,  var = aᵀSa a - uᵀ G⁻¹ u   (u = Wᵀa, from prepare())

Only R changes; Sa, H, background and d are held fixed, exactly as a re-run
with --set observations.mdm_stddev=... would (the background does not use R).

Validation printed: χ² at the control's own settings for both subsets vs. the
saved runs (0.757 control, 0.465 z5), and R rebuilt vs. the pipeline builder.

Run from bayes_opt/:  python scripts/mdm_retune.py
Outputs: figures/exclude_legs/mdm_retune.csv, figures/exclude_legs/mdm_retune.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
Z5_LEGS = {"20230726_1": [0, 2], "20230728_1": [0, 4, 6], "20230728_2": [0, 1], "20230809": [9]}
OUT = "figures/exclude_legs"
MDM = np.round(np.arange(0.005, 0.0401, 0.0025), 4)
CORR = [0.75, 1.5, 2.25, 3.0, 5.0, 10.0, 20.0, 40.0]
REF = dict(mdm=0.025, corr=1.5, meas=0.01)
SHOW = ["nyc_box:total", "nyc_box:natural_gas", "nyc_box:wastewater", "core:total", "core:natural_gas"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
CORR_COL = dict(zip(CORR, ["#b6d5f8", "#84b9f3", "#519ced", "#338ced", "#2370cd", "#1b64be", "#0f4a96", "#0e3d7e"]))


def main():
    S = FactorSolver(CONTROL)
    ag = S.aggregates()
    names = ag["names"]
    eye = np.eye(S.n)
    C_ref = S.mdm_correlation(REF["corr"])
    R_chk = REF["meas"] ** 2 * eye + REF["mdm"] ** 2 * C_ref
    print(f"check: rebuilt R vs pipeline R, max |diff| {np.abs(R_chk - S.R0).max():.2e} "
          f"(max |R| {np.abs(S.R0).max():.2e})")
    drop = S.leg_mask(Z5_LEGS)
    subsets = {"all legs": np.ones(S.n, bool), "drop |z|>5": ~drop}

    rows = []
    for corr in CORR:
        C = C_ref if corr == REF["corr"] else S.mdm_correlation(corr)
        for sname, k in subsets.items():
            for mdm in MDM:
                sol = S.solve(R=REF["meas"] ** 2 * eye + mdm ** 2 * C, keep=k, aggregates=ag)
                rows.append(dict(subset=sname, corr_km=corr, mdm_stddev=mdm, n_obs=sol.n,
                                 reduced_chi2=sol.chi2, log_marginal_likelihood=sol.loglik,
                                 **{f"mean:{q}": v for q, v in zip(names, sol.mean)},
                                 **{f"sd:{q}": v for q, v in zip(names, sol.sd)}))
            print(f"  done corr {corr} km, {sname}", flush=True)
        del C
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/mdm_retune.csv", index=False)

    # validation at the reference settings
    ref = tab[(tab.corr_km == REF["corr"]) & np.isclose(tab.mdm_stddev, REF["mdm"])]
    print("\ncheck: reference settings (mdm 0.025, 1.5 km):")
    print(ref[["subset", "n_obs", "reduced_chi2", "mean:nyc_box:total", "sd:nyc_box:total",
               "mean:core:total", "sd:core:total"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("  expected: all legs χ² 0.757, NYC 84.97 ± 7.85, core 561.05 ± 17.16; "
          "drop |z|>5 χ² 0.465, NYC 99.14, core 561.75 ± 17.56")

    # χ² = 1 and max-likelihood settings per subset / correlation length
    print("\nper subset and correlation length: mdm_stddev at χ² = 1 (interpolated) and at max likelihood")
    summ = []
    for (sname, corr), g in tab.groupby(["subset", "corr_km"], sort=False):
        g = g.sort_values("mdm_stddev")
        x, y = g.mdm_stddev.values, g.reduced_chi2.values
        mdm1 = float(np.interp(1.0, y[::-1], x[::-1])) if y.min() < 1 < y.max() else np.nan
        best = g.loc[g.log_marginal_likelihood.idxmax()]
        summ.append(dict(subset=sname, corr_km=corr, mdm_at_chi2_1=mdm1, mdm_ml=best.mdm_stddev,
                         ll_max=best.log_marginal_likelihood, chi2_at_ml=best.reduced_chi2))
    summ = pd.DataFrame(summ)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    summ.to_csv(f"{OUT}/mdm_retune_summary.csv", index=False)
    bestall = summ.loc[summ.groupby("subset").ll_max.idxmax()]
    print("\nmaximum-likelihood (mdm, corr) per subset:\n",
          bestall[["subset", "corr_km", "mdm_ml", "chi2_at_ml"]].to_string(index=False))

    # totals at selected settings
    print("\ntotals (Gg/yr, posterior ± sd) at: reference, χ² = 1, and max likelihood (1.5 km rows "
          "unless noted)")
    for sname in subsets:
        for label, corr, mdm in [("reference", 1.5, 0.025)] + \
                [(f"χ²=1 @{r.corr_km}km", r.corr_km, r.mdm_at_chi2_1)
                 for r in summ[(summ.subset == sname) & (summ.corr_km == 1.5)].itertuples()] + \
                [(f"ML @{r.corr_km}km", r.corr_km, r.mdm_ml)
                 for r in bestall[bestall.subset == sname].itertuples()]:
            if not np.isfinite(mdm):
                continue
            g = tab[(tab.subset == sname) & (tab.corr_km == corr)].sort_values("mdm_stddev")
            vals = {q: (np.interp(mdm, g.mdm_stddev, g[f"mean:{q}"]), np.interp(mdm, g.mdm_stddev, g[f"sd:{q}"]))
                    for q in SHOW}
            chi2 = np.interp(mdm, g.mdm_stddev, g.reduced_chi2)
            print(f"  {sname:11s} {label:16s} mdm {mdm:.4f} χ² {chi2:.3f} | " +
                  " | ".join(f"{q.split(':')[0][:3]}:{q.split(':')[1][:5]} {m:.1f}±{s:.1f}" for q, (m, s) in vals.items()))

    # ---- figure ------------------------------------------------------------
    fig, axs = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True, sharex=True)
    for row, sname in enumerate(subsets):
        g0 = tab[tab.subset == sname]
        for corr in CORR:
            g = g0[g0.corr_km == corr].sort_values("mdm_stddev")
            kw = dict(color=CORR_COL[corr], lw=2, marker="o", ms=3, label=f"{corr:g} km")
            axs[row, 0].plot(g.mdm_stddev, g.reduced_chi2, **kw)
            axs[row, 1].plot(g.mdm_stddev, g.log_marginal_likelihood - g0.log_marginal_likelihood.max(), **kw)
            m, s = g["mean:nyc_box:total"].values, g["sd:nyc_box:total"].values
            axs[row, 2].plot(g.mdm_stddev, m, **kw)
            if corr == 1.5:
                axs[row, 2].fill_between(g.mdm_stddev, m - s, m + s, color=CORR_COL[corr], alpha=0.15, lw=0)
        axs[row, 0].axhline(1, color=INK, lw=1, ls="--")
        axs[row, 1].set_ylim(-400, 20)
        for ax in axs[row]:
            ax.axvline(REF["mdm"], color=INK2, lw=0.8, ls=":")
        axs[row, 0].set_title(f"{sname}: reduced χ² (dashed = 1; dotted = current 0.025)", fontsize=9, color=INK, loc="left")
        axs[row, 1].set_title(f"{sname}: log marginal likelihood − max", fontsize=9, color=INK, loc="left")
        axs[row, 2].set_title(f"{sname}: NYC box posterior (band = ±1σ at 1.5 km)", fontsize=9, color=INK, loc="left")
        axs[row, 2].set_ylabel("Gg CH₄/yr", fontsize=8, color=INK2)
    for ax in axs.ravel():
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    for ax in axs[1]:
        ax.set_xlabel("mdm_stddev (ppm)", fontsize=8, color=INK2)
    axs[0, 0].legend(title="MDM correlation length", fontsize=8, title_fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/mdm_retune.png", dpi=140)
    print("wrote", f"{OUT}/mdm_retune.csv", f"{OUT}/mdm_retune_summary.csv", f"{OUT}/mdm_retune.png")


if __name__ == "__main__":
    main()
