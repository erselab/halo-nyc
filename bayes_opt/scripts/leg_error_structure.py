#!/usr/bin/env python3
"""Which error structure do the data want: per-leg offsets, per-leg trends, or
a spatial field? (§35) -- from the control's saved factors, no re-run.

A per-leg additive offset solved *jointly* with the fluxes (prior σ_leg) is
exactly an extra term σ_leg² B Bᵀ in R (B = same-leg indicator), and a per-leg
linear trend in elapsed time (σ_trend = 1σ at the leg ends) is σ_trend² T Tᵀ
(T = per-leg centred, scaled time). Neither needs the Jacobian. Models, each
with its parameters fitted by maximum marginal likelihood (Nelder-Mead on log σ):

  M0  meas + MDM(1.5 km)                       (current form)
  M1  meas + MDM(40 km)                        (§34.5 best one-component)
  M2  meas + MDM(1.5 km) + leg offset
  M3  meas + MDM(1.5 km) + leg offset + leg trend
  M4  M3 + MDM(40 km)
  M5  M4 with the prior-covariance scale α also free
  M6  meas + leg offset + MDM(40 km), no trend (trends absorb flux gradients)
  M7  M6 with α free

Reported per model: ΔlogL, AIC/BIC, reduced χ², whitened-innovation lag-1
autocorrelation / kurtosis / beyond-3σ, legs with |z|>3 under the model's own
R, the implied joint leg offsets (σ_leg² Bᵀ G⁻¹ d), and NYC-box / category
totals with posterior σ.

Run from bayes_opt/:  python scripts/leg_error_structure.py
Outputs: figures/leg_structure/leg_error_structure.csv, leg_offsets_joint.csv,
         leg_error_structure.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
FLIGHT_DATA_DIR = "/scratch/scrowel3_lab/halo-nyc/flight_data"
OUT = "figures/leg_structure"
SHOW = ["nyc_box:total", "nyc_box:natural_gas", "nyc_box:wastewater", "core:total",
        "core:natural_gas", "core:landfill", "core:wastewater"]
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"

MODELS = {
    "M0 meas+MDM1.5": ["meas", "a"],
    "M1 meas+MDM40": ["meas", "b"],
    "M2 +leg offset": ["meas", "a", "leg"],
    "M3 +leg offset+trend": ["meas", "a", "leg", "trend"],
    "M4 +leg+trend+MDM40": ["meas", "a", "leg", "trend", "b"],
    "M5 M4 + α free": ["meas", "a", "leg", "trend", "b", "alpha"],
    "M6 meas+leg+MDM40": ["meas", "leg", "b"],
    "M7 M6 + α free": ["meas", "leg", "b", "alpha"],
}
START = dict(meas=0.008, a=0.015, b=0.02, leg=0.015, trend=0.01, alpha=1.0)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=None,
                    help="comma-separated model ids to fit (e.g. M0,M2,M6,M7); M2 is the "
                         "flux-gradient baseline and is added if missing")
    args = ap.parse_args()
    models = MODELS
    tag = ""
    if args.models:
        want = [m.strip() for m in args.models.split(",")]
        if "M2" not in want:
            want.append("M2")
        models = {k: v for k, v in MODELS.items() if k.split()[0] in want}
        tag = "_" + "".join(sorted(k.split()[0] for k in models))
    os.makedirs(OUT, exist_ok=True)
    S = FactorSolver(CONTROL)
    assert S.used.all()
    ag = S.aggregates()
    n = S.n
    ids, t = S.view.legs(FLIGHT_DATA_DIR)
    fl = S.view.flight
    key = fl * 1000 + ids
    legs = np.unique(key)
    B = (key[:, None] == legs[None, :]).astype(float)                 # n x n_legs
    T = np.zeros_like(B)
    for j, k in enumerate(legs):
        m = key == k
        tc = t[m] - t[m].mean()
        T[m, j] = tc / max(np.abs(tc).max(), 1e-9)                    # -1..1 along the leg
    BB, TT = B @ B.T, T @ T.T
    eye = np.eye(n)
    C15, C40 = S.mdm_correlation(1.5), S.mdm_correlation(40.0)
    print(f"{n} receptors, {legs.size} legs; R(current) check vs pipeline: "
          f"{np.abs(0.01 ** 2 * eye + 0.025 ** 2 * C15 - S.R0).max():.1e}")

    def build(p):
        R = p.get("meas", 0) ** 2 * eye
        if "a" in p: R = R + p["a"] ** 2 * C15
        if "b" in p: R = R + p["b"] ** 2 * C40
        if "leg" in p: R = R + p["leg"] ** 2 * BB
        if "trend" in p: R = R + p["trend"] ** 2 * TT
        return R

    def nll(logp, names):
        p = dict(zip(names, np.exp(logp)))
        try:
            return -S.solve(alpha=p.get("alpha", 1.0), R=build(p)).loglik
        except np.linalg.LinAlgError:
            return 1e12

    rows, fits = [], {}
    ref_ll = None
    for label, names in models.items():
        x0 = np.log([START[k] for k in names])
        if fits:  # warm-start from the best model already fitted
            prev = max(fits.values(), key=lambda f: f["ll"])
            x0 = np.log([prev["p"].get(k, START[k]) for k in names])
        r = minimize(nll, x0, args=(names,), method="Nelder-Mead",
                     options=dict(maxiter=400, xatol=1e-3, fatol=0.05))
        p = dict(zip(names, np.exp(r.x)))
        R = build(p)
        sol = S.solve(alpha=p.get("alpha", 1.0), R=R, aggregates=ag, residuals=True)
        fits[label] = dict(p=p, ll=sol.loglik)
        ref_ll = sol.loglik if ref_ll is None else ref_ll
        # whitened innovations, track-ordered per flight
        w = sol.whitened
        lag1 = []
        for f in np.unique(fl):
            m = np.flatnonzero(fl == f)
            o = m[np.argsort(t[m], kind="stable")]
            lag1.append(np.corrcoef(w[o][:-1], w[o][1:])[0, 1])
        # leg-mean z under this R, and implied joint leg offsets
        z = []
        for j in range(legs.size):
            m = B[:, j] > 0
            one = np.ones(m.sum())
            z.append(sol.residual[m].mean() / (np.sqrt(one @ R[np.ix_(m, m)] @ one) / m.sum()))
        z = np.array(z)
        joint = p.get("leg", 0) ** 2 * (B.T @ sol.Gd)
        # does the trend term take over along-leg flux gradients?  flux (+bc/buffer)
        # increment in obs space, H(x̂ - xa) = alpha HSH G⁻¹ d, regressed on each leg's ramp
        dx_obs = p.get("alpha", 1.0) * (S.HSH @ sol.Gd)
        flux_slope = (T * dx_obs[:, None]).sum(0) / (T ** 2).sum(0)      # ppm at leg end
        trend_fit = p.get("trend", 0) ** 2 * (T.T @ sol.Gd)               # ppm at leg end
        fits[label]["flux_slope"] = flux_slope
        fits[label]["trend_fit"] = trend_fit
        k_par = len(names)
        rows.append(dict(model=label, n_params=k_par, loglik=sol.loglik, d_loglik=sol.loglik - ref_ll,
                         AIC=2 * k_par - 2 * sol.loglik, BIC=k_par * np.log(n) - 2 * sol.loglik,
                         chi2=sol.chi2, dofs=sol.dofs, white_sd=w.std(),
                         white_kurt=stats.kurtosis(w), white_gt3=np.mean(np.abs(w) > 3),
                         lag1_min=min(lag1), lag1_max=max(lag1), lag1_mean=np.mean(lag1),
                         legs_z_gt3=int((np.abs(z) > 3).sum()), max_abs_z=np.abs(z).max(),
                         joint_leg_offset_rms=np.sqrt(np.mean(joint ** 2)),
                         joint_leg_offset_max=np.abs(joint).max(),
                         flux_slope_rms=np.sqrt(np.mean(flux_slope ** 2)),
                         trend_fit_rms=np.sqrt(np.mean(trend_fit ** 2)),
                         **{f"p:{k}": v for k, v in p.items()},
                         **{f"mean:{q}": v for q, v in zip(sol.names, sol.mean)},
                         **{f"sd:{q}": v for q, v in zip(sol.names, sol.sd)}))
        if "leg" in p:
            fits[label]["joint"] = joint
        print(f"{label:24s} logL {sol.loglik:10.1f} (Δ {sol.loglik - ref_ll:+8.1f}) χ² {sol.chi2:.3f} "
              f"lag1 {np.mean(lag1):.2f} kurt {stats.kurtosis(w):+.2f} |z|>3 legs {(np.abs(z) > 3).sum():2d} | "
              + " ".join(f"{k}={v:.4f}" for k, v in p.items()), flush=True)

    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/leg_error_structure{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n" + tab[["model", "n_params", "d_loglik", "AIC", "BIC", "chi2", "dofs", "lag1_mean",
                      "white_kurt", "white_gt3", "legs_z_gt3", "joint_leg_offset_rms",
                      "flux_slope_rms", "trend_fit_rms"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\ntotals (Gg/yr, posterior ± sd):")
    for r in rows:
        print(f"  {r['model']:24s} " + " | ".join(
            f"{q.replace('nyc_box', 'nyc').replace('core', 'core')} {r['mean:' + q]:.1f}±{r['sd:' + q]:.1f}"
            for q in SHOW))

    # trend vs flux gradients: how much along-leg flux gradient does each trend model keep?
    base = fits["M2 +leg offset"]["flux_slope"]
    print("\nalong-leg flux gradient (ppm at leg end), relative to M2 (no trend):")
    for lab, f in fits.items():
        fs = f["flux_slope"]
        keep = (fs @ base) / (base @ base)            # regression of this model's slopes on M2's
        r = np.corrcoef(fs, base)[0, 1]
        tr = f["trend_fit"]
        rt = np.corrcoef(tr, base)[0, 1] if np.any(tr) else np.nan
        print(f"  {lab:24s} flux-slope rms {np.sqrt(np.mean(fs ** 2)):.4f}  kept vs M2 {keep:5.2f} "
              f"(r {r:+.2f}) | trend-fit rms {np.sqrt(np.mean(tr ** 2)):.4f}, corr with M2 flux slopes {rt:+.2f}")

    # joint leg offsets of the best leg model vs. leg labels
    best = tab.loc[tab.loglik.idxmax(), "model"]
    jl = [dict(flight=S.view.flight_ids[k // 1000], leg=int(k % 1000), n=int(B[:, j].sum()),
               **{f"joint_offset:{lab}": f["joint"][j] for lab, f in fits.items() if "joint" in f})
          for j, k in enumerate(legs)]
    pd.DataFrame(jl).to_csv(f"{OUT}/leg_offsets_joint{tag}.csv", index=False)

    # figure: ΔlogL by model, and NYC box / core NG by model
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6), constrained_layout=True)
    y = np.arange(len(tab))[::-1]
    axs[0].barh(y, tab.d_loglik, color="#257de0", height=0.6)
    axs[0].set_yticks(y); axs[0].set_yticklabels(tab.model, fontsize=8)
    axs[0].set_title("log marginal likelihood − M0", fontsize=9, color=INK, loc="left")
    for ax, q in ((axs[1], "nyc_box:total"), (axs[2], "core:natural_gas")):
        ax.errorbar(tab[f"mean:{q}"], y, xerr=tab[f"sd:{q}"], fmt="o", color="#257de0", ms=6, capsize=3)
        ax.set_yticks(y); ax.set_yticklabels(tab.model, fontsize=8)
        ax.set_title(f"{q} (Gg/yr, ±1σ)", fontsize=9, color=INK, loc="left")
    for ax in axs:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.savefig(f"{OUT}/leg_error_structure{tag}.png", dpi=140)
    print(f"\nbest model: {best}; wrote {OUT}/")


if __name__ == "__main__":
    main()
