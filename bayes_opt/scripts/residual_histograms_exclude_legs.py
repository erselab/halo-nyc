#!/usr/bin/env python3
"""Residual distributions with and without the persistent bad legs (§33.5).

Compares posterior residuals (enhancement - modeled, ppm) of:
  control      runs/inv_m3t_6flight, all receptors
  control@kept the same control residuals restricted to the receptors each
               exclusion run kept (isolates the effect of *removing* the tails
               from the effect of *re-fitting* without them)
  drop |z|>5   runs/m3t_exlegs_z5_6flight, kept receptors
  drop |z|>3   runs/m3t_exlegs_z3_6flight, kept receptors

Gaussianity is summarised by skewness, excess kurtosis, the ratio of a robust
sigma (1.4826 MAD) to the standard deviation (1 for a Gaussian, < 1 for heavy
tails), and the fraction beyond 3 sigma (0.27% for a Gaussian). Formal
normality-test p-values are not reported: receptors are strongly
along-track correlated, so the effective sample size is far below n.

Run from bayes_opt/:  python scripts/residual_histograms_exclude_legs.py
Outputs: figures/exclude_legs/residual_histograms_pooled.png,
         figures/exclude_legs/residual_histograms_by_flight.png,
         figures/exclude_legs/residual_gaussianity.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inventory_comparison as IC  # noqa: E402

OUT = "figures/exclude_legs"
RUNS = {"control": "runs/inv_m3t_6flight",
        "z5": "runs/m3t_exlegs_z5_6flight",
        "z3": "runs/m3t_exlegs_z3_6flight"}
# reference categorical palette, fixed order
COL = {"control": "#666666", "z5": "#f47230", "z3": "#6a4ce2"}
LAB = {"control": "control (all legs)", "z5": "drop |z|>5 (refit)", "z3": "drop |z|>3 (refit)"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def summary(r):
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    rob = 1.4826 * np.median(np.abs(r - np.median(r)))
    return dict(n=r.size, mean=r.mean(), sd=sd, robust_sd=rob, robust_over_sd=rob / sd,
                skew=stats.skew(r), excess_kurtosis=stats.kurtosis(r),
                frac_beyond_3sd=np.mean(np.abs(r - r.mean()) > 3 * sd))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    B = {k: IC.Bundle(k, p) for k, p in RUNS.items()}
    r_ctl = B["control"].resid
    fl = B["control"].receptors["receptor_flight"].astype(int)
    fids = B["control"].flight_ids
    keep = {k: B[k].good for k in ("z5", "z3")}

    sets = {  # name -> (residuals, flight index)
        "control": (r_ctl, fl),
        "control@kept z5": (r_ctl[keep["z5"]], fl[keep["z5"]]),
        "z5": (B["z5"].resid[keep["z5"]], fl[keep["z5"]]),
        "control@kept z3": (r_ctl[keep["z3"]], fl[keep["z3"]]),
        "z3": (B["z3"].resid[keep["z3"]], fl[keep["z3"]]),
    }
    rows = []
    for name, (r, f) in sets.items():
        rows.append(dict(set=name, flight="all", **summary(r)))
        for i, fid in enumerate(fids):
            rows.append(dict(set=name, flight=fid, **summary(r[f == i])))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/residual_gaussianity.csv", index=False)
    pd.set_option("display.width", 160)
    show = tab[tab.flight == "all"][["set", "n", "sd", "robust_sd", "robust_over_sd",
                                     "skew", "excess_kurtosis", "frac_beyond_3sd"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print()
    piv = tab[tab.flight != "all"].pivot(index="flight", columns="set", values="excess_kurtosis")
    print("excess kurtosis by flight\n", piv[list(sets)].to_string(float_format=lambda v: f"{v:+.2f}"))

    # ---- pooled figure: linear hist, log hist, normal Q-Q --------------------
    bins = np.linspace(-0.16, 0.16, 81)
    xs = np.linspace(bins[0], bins[-1], 400)
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True)
    for k in ("control", "z5", "z3"):
        r = sets[k][0]
        s = summary(r)
        lab = f"{LAB[k]}: n={s['n']}, sd={s['sd']:.3f}, kurt={s['excess_kurtosis']:+.2f}"
        for ax in axs[:2]:
            ax.hist(r, bins=bins, density=True, histtype="step", lw=2, color=COL[k], label=lab)
            ax.plot(xs, stats.norm.pdf(xs, s["mean"], s["sd"]), color=COL[k], lw=1, ls="--")
        osm, osr = stats.probplot(r / s["sd"], dist="norm", fit=False)
        axs[2].plot(osm, osr, ".", ms=2, color=COL[k], label=LAB[k])
    axs[0].set_ylim(0, 33)  # headroom so the legend clears the peak
    axs[1].set_yscale("log"); axs[1].set_ylim(1e-2, None)
    axs[2].plot([-4, 4], [-4, 4], color=INK, lw=1)
    axs[2].set_xlim(-4.2, 4.2); axs[2].set_ylim(-6, 6)
    axs[0].set_title("posterior residual, pooled 6 flights (dashed = Gaussian, same mean/sd)",
                     fontsize=9, color=INK, loc="left")
    axs[1].set_title("same, log density: tails", fontsize=9, color=INK, loc="left")
    axs[2].set_title("normal Q-Q (residual / sd); straight line = Gaussian", fontsize=9, color=INK, loc="left")
    for ax in axs[:2]:
        ax.set_xlabel("posterior residual (ppm)", fontsize=8, color=INK2)
        ax.set_ylabel("density", fontsize=8, color=INK2)
    axs[2].set_xlabel("theoretical normal quantile", fontsize=8, color=INK2)
    axs[2].set_ylabel("sample quantile (residual / sd)", fontsize=8, color=INK2)
    axs[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    axs[2].legend(fontsize=8, frameon=False, loc="upper left", markerscale=4)
    for ax in axs:
        style(ax)
    fig.savefig(f"{OUT}/residual_histograms_pooled.png", dpi=150)
    plt.close(fig)

    # ---- per-flight grid: control vs control@kept z3 vs z3 refit ------------
    fig, axs = plt.subplots(2, 3, figsize=(16, 8.5), constrained_layout=True, sharex=True)
    for ax, (i, fid) in zip(axs.ravel(), enumerate(fids)):
        for name, col, ls, lab in (("control", COL["control"], "-", "control (all legs)"),
                                   ("control@kept z3", COL["control"], ":", "control, kept receptors only"),
                                   ("z3", COL["z3"], "-", "drop |z|>3 refit")):
            r, f = sets[name]
            r = r[f == i]
            s = summary(r)
            ax.hist(r, bins=bins, density=True, histtype="step", lw=2, ls=ls, color=col,
                    label=f"{lab} (n={s['n']}, kurt {s['excess_kurtosis']:+.2f})")
        sz = summary(sets["z3"][0][sets["z3"][1] == i])
        ax.plot(xs, stats.norm.pdf(xs, sz["mean"], sz["sd"]), color=COL["z3"], lw=1, ls="--")
        ax.set_title(fid, fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
        ax.set_xlabel("posterior residual (ppm)", fontsize=8, color=INK2)
        style(ax)
    fig.suptitle("Per-flight residual histograms (dashed = Gaussian matched to the |z|>3 refit)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.savefig(f"{OUT}/residual_histograms_by_flight.png", dpi=150)
    print("wrote", f"{OUT}/residual_histograms_pooled.png", f"{OUT}/residual_histograms_by_flight.png")


if __name__ == "__main__":
    main()
