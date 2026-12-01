#!/usr/bin/env python3
"""Posterior residuals under the max-likelihood error model, from saved factors.

Best fit from scripts/mdm_sa_scale.py (all legs): α = 1.5 (Sa scale),
measurement σ = 0.005 ppm, MDM σ = 0.0275 ppm at 40 km correlation. For any
(α, R):  G = α H Sa Hᵀ + R,  posterior residual  z - H x̂ = R G⁻¹ d.

Two views, control (current settings) vs. best fit:
  * raw posterior residuals (ppm): maps, along-track with leg means, histograms;
  * whitened innovations w = L⁻¹ d (G = L Lᵀ, receptors in track order): iid
    N(0, 1) if the error model (α Sa, R) is right. Their spread, tails and
    lag-1 autocorrelation are the real test of the error model, since raw
    residuals under a long-correlation R are *supposed* to keep leg-scale
    structure.
Also the §24 leg-mean z-test, with each model's own R.

Validation: R_old G_old⁻¹ d reproduces the control bundle's saved residuals.

Run from bayes_opt/:  python scripts/residuals_best_fit.py
Outputs (figures/exclude_legs/): residuals_best_fit_maps.png,
  residuals_best_fit_distributions.png, residuals_best_fit_stats.csv,
  residuals_best_fit_legs.csv
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import cho_factor, cho_solve, solve_triangular
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import aggregate_information as AI  # noqa: E402
import mdm_retune as MR  # noqa: E402
import plot_dropped_legs as PD  # noqa: E402
from halo_oe.obs_error import build_obs_error_covariance  # noqa: E402

OUT = "figures/exclude_legs"
BEST = dict(alpha=1.5, meas=0.005, mdm=0.0275, corr=40.0)
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b52b2c"])
C_CTL, C_BEST = "#666666", "#257de0"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    P = AI.prepare(AI.CONTROL)
    b, d = P["b"], P["d"]
    Lt = np.tril(P["L"]); G_old = Lt @ Lt.T
    lat = np.asarray(b.receptors["receptor_lat"], float)
    lon = np.asarray(b.receptors["receptor_lon"], float)
    fl = b.receptors["receptor_flight"].astype(int)
    R_old = np.zeros_like(G_old)
    for f in np.unique(fl):
        m = np.flatnonzero(fl == f)
        R_old[np.ix_(m, m)] = build_obs_error_covariance(lat[m], lon[m], b.cfg).matrix.toarray()
    HSH = G_old - R_old

    # control: residual = R G⁻¹ d, validated against the saved bundle
    r_ctl = R_old @ cho_solve((Lt, True), d)
    print(f"check: R G⁻¹ d vs saved control residual, max |diff| {np.abs(r_ctl - b.resid).max():.2e} ppm")
    w_ctl = solve_triangular(Lt, d, lower=True)
    del Lt, G_old

    # best fit
    C40 = MR.corr_matrix(lat, lon, fl, BEST["corr"])
    R_new = BEST["meas"] ** 2 * np.eye(d.size) + BEST["mdm"] ** 2 * C40
    G_new = BEST["alpha"] * HSH + R_new
    cf = cho_factor(G_new, lower=True)
    r_best = R_new @ cho_solve(cf, d)
    w_best = solve_triangular(np.tril(cf[0]), d, lower=True)
    print(f"best fit: reduced χ² = {d @ cho_solve(cf, d) / d.size:.3f} (expected ≈ 0.963)")

    # per-flight stats; receptors are stored in track order within each flight?
    rows = []
    for i, fid in enumerate(b.flight_ids):
        fm, flat, flon, t, ids = PD.leg_ids(b, fid)
        ordered = np.all(np.diff(t) >= 0)
        for name, r, w in (("control", r_ctl, w_ctl), ("best fit", r_best, w_best)):
            rr, ww = r[fm], w[fm]
            o = np.argsort(t, kind="stable")
            rows.append(dict(flight=fid, model=name, n=int(fm.sum()),
                             resid_rms=np.sqrt(np.mean(rr ** 2)), resid_mean=rr.mean(),
                             resid_kurtosis=stats.kurtosis(rr),
                             white_sd=ww.std(ddof=1), white_kurtosis=stats.kurtosis(ww),
                             white_frac_gt3=np.mean(np.abs(ww) > 3),
                             white_lag1=np.corrcoef(ww[o][:-1], ww[o][1:])[0, 1],
                             track_ordered=bool(ordered)))
    st = pd.DataFrame(rows)
    for name, r, w in (("control", r_ctl, w_ctl), ("best fit", r_best, w_best)):
        rows.append(dict(flight="all", model=name, n=d.size, resid_rms=np.sqrt(np.mean(r ** 2)),
                         resid_mean=r.mean(), resid_kurtosis=stats.kurtosis(r),
                         white_sd=w.std(ddof=1), white_kurtosis=stats.kurtosis(w),
                         white_frac_gt3=np.mean(np.abs(w) > 3), white_lag1=np.nan, track_ordered=True))
    st = pd.DataFrame(rows)
    st.to_csv(f"{OUT}/residuals_best_fit_stats.csv", index=False)
    pd.set_option("display.width", 200)
    print(st.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # leg-mean z with each model's own R
    legrows = []
    for i, fid in enumerate(b.flight_ids):
        fm, flat, flon, t, ids = PD.leg_ids(b, fid)
        idx = np.flatnonzero(fm)
        for l in np.unique(ids):
            m = idx[ids == l]
            one = np.ones(m.size)
            for name, r, R in (("control", r_ctl, R_old), ("best fit", r_best, R_new)):
                sd = np.sqrt(one @ R[np.ix_(m, m)] @ one) / m.size
                legrows.append(dict(flight=fid, leg=int(l), n=m.size, model=name,
                                    leg_mean=r[m].mean(), z=r[m].mean() / sd))
    lg = pd.DataFrame(legrows)
    lg.to_csv(f"{OUT}/residuals_best_fit_legs.csv", index=False)
    piv = lg.pivot_table(index=["flight", "leg"], columns="model", values=["leg_mean", "z"])
    print("\nlegs with |z| > 3 under each model's own R:",
          {m: int((lg[lg.model == m].z.abs() > 3).sum()) for m in ("control", "best fit")}, "of", lg.leg.size // 2)
    print("largest |leg mean| (ppm) per model:",
          {m: round(float(lg[lg.model == m].leg_mean.abs().max()), 4) for m in ("control", "best fit")})
    big = piv[(piv[("z", "control")].abs() > 5)]
    print("the |z|>5 control legs under the best fit:\n", big.to_string(float_format=lambda v: f"{v:+.3f}"))

    # ---- figure 1: per-flight maps + along-track ----------------------------
    fids = b.flight_ids
    norm = TwoSlopeNorm(0, -0.08, 0.08)
    fig, axs = plt.subplots(len(fids), 3, figsize=(18, 4.6 * len(fids)),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.3]), constrained_layout=True)
    for row, fid in zip(axs, fids):
        fm, flat, flon, t, ids = PD.leg_ids(b, fid)
        tmin = (t - t.min()) / 60
        for ax, r, ttl in ((row[0], r_ctl, "control"), (row[1], r_best, "best-fit error model")):
            rr = r[fm]
            sc = ax.scatter(flon, flat, s=6, c=rr, cmap=DIV, norm=norm, lw=0)
            ax.set_title(f"{fid}: {ttl} (rms {np.sqrt(np.mean(rr ** 2)):.4f} ppm)", fontsize=9, color=INK, loc="left")
            ax.set_aspect(1 / np.cos(np.radians(np.mean(flat))))
            style(ax)
        ax = row[2]
        for r, col, lab in ((r_ctl, C_CTL, "control"), (r_best, C_BEST, "best fit")):
            rr = r[fm]
            ax.scatter(tmin, rr, s=3, color=col, alpha=0.5, lw=0)
            for l in np.unique(ids):
                m = ids == l
                ax.plot([tmin[m].min(), tmin[m].max()], [rr[m].mean()] * 2, color=col, lw=2.2,
                        solid_capstyle="round", label=lab if l == 0 else None)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-0.15, 0.15)
        ax.set_title("along track: dots = receptors, bars = leg means", fontsize=9, color=INK, loc="left")
        ax.set_xlabel("minutes since first receptor", fontsize=8, color=INK2)
        ax.set_ylabel("posterior residual (ppm)", fontsize=8, color=INK2)
        ax.legend(fontsize=8, frameon=False, loc="upper right")
        style(ax)
    cb = fig.colorbar(sc, ax=axs[-1, :2], orientation="horizontal", shrink=0.5, aspect=40, extend="both")
    cb.set_label("posterior residual (ppm)", fontsize=8, color=INK2)
    fig.savefig(f"{OUT}/residuals_best_fit_maps.png", dpi=110)
    plt.close(fig)

    # ---- figure 2: distributions -------------------------------------------
    fig, axs = plt.subplots(1, 4, figsize=(20, 4.8), constrained_layout=True)
    bins = np.linspace(-0.16, 0.16, 81)
    for r, col, lab in ((r_ctl, C_CTL, "control"), (r_best, C_BEST, "best fit")):
        axs[0].hist(r, bins=bins, density=True, histtype="step", lw=2, color=col,
                    label=f"{lab}: rms {np.sqrt(np.mean(r ** 2)):.4f}, kurt {stats.kurtosis(r):+.2f}")
    axs[0].set_yscale("log"); axs[0].set_ylim(1e-2, None)
    axs[0].set_title("posterior residual (ppm), log density", fontsize=9, color=INK, loc="left")
    wb = np.linspace(-6, 6, 97)
    xs = np.linspace(-6, 6, 300)
    for ax, w, col, lab in ((axs[1], w_ctl, C_CTL, "control"), (axs[2], w_best, C_BEST, "best fit")):
        ax.hist(w, bins=wb, density=True, color=col, alpha=0.6, lw=0)
        ax.plot(xs, stats.norm.pdf(xs), color=INK, lw=1.2, ls="--", label="N(0, 1)")
        ax.set_yscale("log"); ax.set_ylim(1e-4, 1)
        ax.set_title(f"whitened innovations, {lab}: sd {w.std():.2f}, kurt {stats.kurtosis(w):+.2f}, "
                     f"|w|>3 {100 * np.mean(np.abs(w) > 3):.2f}%", fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=8, frameon=False)
    for w, col, lab in ((w_ctl, C_CTL, "control"), (w_best, C_BEST, "best fit")):
        osm, osr = stats.probplot(w, dist="norm", fit=False)
        axs[3].plot(osm, osr, ".", ms=2, color=col, label=lab)
    axs[3].plot([-4, 4], [-4, 4], color=INK, lw=1)
    axs[3].set_xlim(-4.2, 4.2); axs[3].set_ylim(-8, 8)
    axs[3].set_title("whitened innovations: normal Q-Q", fontsize=9, color=INK, loc="left")
    axs[3].legend(fontsize=8, frameon=False, markerscale=4)
    for ax in axs:
        style(ax)
    axs[0].legend(fontsize=8, frameon=False)
    fig.savefig(f"{OUT}/residuals_best_fit_distributions.png", dpi=140)
    print("wrote figures")


if __name__ == "__main__":
    main()
