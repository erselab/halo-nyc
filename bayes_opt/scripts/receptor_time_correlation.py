#!/usr/bin/env python3
"""Leg-tied vs continuous-in-time systematic error (exact re-solves from saved factors).

The leg term of M6 makes the error a step function: constant along each leg, free to
jump at turns (B Σ_ℓ Bᵀ). An instrument drift (taxonomy 2c: calibration varying with
flight time and altitude) is instead a continuous process with no notion of legs:
    K_t[i, j] = exp(−|t_i − t_j| / τ)        (receptors of the same flight; 0 across flights)
This compares the two on the same data as scripts/leg_time_correlation.py: background
= lower-envelope plane only, no per-flight offset, R always containing white noise and
the 40 km mismatch (σ_D² C₄₀). σ's are refitted by maximum marginal likelihood.
  leg, independent           s² I + σ_J² B Bᵀ + σ_D² C₄₀                 (reference)
  leg, jump + drift          best fit from leg_time_correlation.csv (re-evaluated)
  time only, τ               s² I + σ_t² K_t(τ) + σ_D² C₄₀, τ profiled, then fitted
  time + leg jumps, τ        + σ_J² B Bᵀ: are steps at turns still needed?
  time + altitude            + σ_a² (a_i − ā_f)(a_j − ā_f) per flight: a random slope of the
                             error on aircraft altitude (and a variant shared across flights)
Diagnostics of the fitted systematic component e = Σ_sys G⁻¹ d (Σ_sys = all but white
and 40 km terms): its rms step between consecutive legs, its rms variation within legs,
and the within-leg correlation of e with the prior-modelled enhancement H xa (positive =
the error term is absorbing modelled flux structure).

Run from bayes_opt/:  python scripts/receptor_time_correlation.py
Output: figures/background_sensitivity/receptor_time_correlation.csv
"""
import os
import sys
import warnings

import h5py
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from halo_oe.background import _resolve_flight_data_path  # noqa: E402
from m6_factor_followups import emission_split, FLIGHT_DATA_DIR  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
CONTROL = "runs/inv_m3t_6flight"
OUT = "figures/background_sensitivity"
TAUS = [10, 30, 90, 240]


def main():
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    ag = S.aggregates(); names = list(ag["names"])
    inyc, icore = names.index("nyc_box:total"), names.index("core:total")
    core, other = emission_split(S)
    u = S.used
    fl = v.flight[u]
    sd0 = v.cfg.get_float("offset", "stddev")
    same_f = (fl[:, None] == fl[None, :])
    HSH = core + other - sd0 ** 2 * same_f                             # no per-flight offset
    ids, t = v.legs(FLIGHT_DATA_DIR)
    key = (v.flight * 1000 + ids)[u]
    ulegs = np.unique(key)
    B = (key[:, None] == ulegs[None, :]).astype(float)
    BB = B @ B.T
    tu = t[u]
    dt = np.abs(tu[:, None] - tu[None, :])
    # aircraft altitude per receptor (same receptor order as the Jacobian)
    alt = np.full(v.flight.size, np.nan)
    for i, fid in enumerate(v.flight_ids):
        with h5py.File(_resolve_flight_data_path(fid, FLIGHT_DATA_DIR), "r") as f:
            alt[v.flight == i] = np.asarray(f["flight_alt"][:], float)
    au = alt[u] / 1e3                                                   # km
    ac = au - np.array([au[fl == f].mean() for f in range(len(v.flight_ids))])[fl]
    A_flt = np.outer(ac, ac) * same_f                                   # per-flight random slope
    A_glb = np.outer(ac, ac)                                            # one slope for all flights
    C40 = S.mdm_correlation(40.0)
    eye = np.eye(S.n)
    z = np.load(SENS); sens = {k: z[k] for k in z.files}
    b, *_ = build_background(v, sens, r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], ids, t,
                             **{**CTRL, "legs": False})
    d = (r["receptor_obs"] - b - r["prior_modeled"])[u]
    hxa = r["prior_modeled"][u]
    print(f"n = {S.n}; altitude range within flights: "
          + ", ".join(f"{np.ptp(au[fl == f]) * 1e3:.0f} m" for f in range(len(v.flight_ids))), flush=True)

    Kcache = {}

    def Kt(tau_min):
        k = round(float(tau_min), 3)
        if k not in Kcache:
            if len(Kcache) > 2:
                Kcache.pop(next(iter(Kcache)))
            Kcache[k] = np.exp(-dt / (tau_min * 60.0)) * same_f
        return Kcache[k]

    def sys_cov(p):
        Ssys = np.zeros_like(HSH)
        if p.get("jump", 0) > 0:
            Ssys += p["jump"] ** 2 * BB
        if p.get("drift", 0) > 0:                                       # leg drift (leg mid-times)
            tl = np.array([tu[key == k].mean() for k in ulegs])
            fleg = ulegs // 1000
            Sl = p["drift"] ** 2 * np.exp(-np.abs(tl[:, None] - tl[None, :]) / (p["leg_tau_min"] * 60)) \
                * (fleg[:, None] == fleg[None, :])
            Ssys += B @ Sl @ B.T
        if p.get("time", 0) > 0:
            Ssys += p["time"] ** 2 * Kt(p["tau_min"])
        if p.get("alt_f", 0) > 0:
            Ssys += p["alt_f"] ** 2 * A_flt
        if p.get("alt_g", 0) > 0:
            Ssys += p["alt_g"] ** 2 * A_glb
        return Ssys

    def loglik(p):
        Ssys = sys_cov(p)
        R = p["meas"] ** 2 * eye + p["b"] ** 2 * C40 + Ssys
        cf = cho_factor(HSH + R, lower=True, check_finite=False)
        Gd = cho_solve(cf, d, check_finite=False)
        return -0.5 * (d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + d.size * np.log(2 * np.pi)), cf, Gd, R, Ssys

    def fit(free, fixed, x0):
        def nll(lp):
            try:
                return -loglik({**fixed, **dict(zip(free, np.exp(lp)))})[0]
            except np.linalg.LinAlgError:
                return 1e12
        res = minimize(nll, np.log(x0), method="Nelder-Mead",
                       options=dict(maxiter=50 * len(free), xatol=2e-3, fatol=0.05))
        return {**fixed, **dict(zip(free, np.exp(res.x)))}

    rows = []

    def report(label, p):
        ll, cf, Gd, R, Ssys = loglik(p)
        U = ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        e = Ssys @ Gd                                                    # fitted systematic component
        lm = np.array([e[key == k].mean() for k in ulegs])
        within = e - lm[np.searchsorted(ulegs, key)]
        hw = hxa - np.array([hxa[key == k].mean() for k in ulegs])[np.searchsorted(ulegs, key)]
        o = np.lexsort((np.array([tu[key == k].mean() for k in ulegs]), ulegs // 1000))
        steps = [lm[o[i + 1]] - lm[o[i]] for i in range(len(o) - 1) if ulegs[o[i]] // 1000 == ulegs[o[i + 1]] // 1000]
        row = dict(case=label, **{k: (p.get(k, 0) * 1e3 if k not in ("tau_min", "leg_tau_min") else p.get(k, np.nan))
                                  for k in ("meas", "b", "jump", "drift", "leg_tau_min", "time", "tau_min")},
                   alt_flight_ppb_per_km=p.get("alt_f", 0) * 1e3, alt_global_ppb_per_km=p.get("alt_g", 0) * 1e3,
                   loglik=ll, chi2=float(d @ Gd) / d.size,
                   dofs=float(d.size - np.trace(cho_solve(cf, R, check_finite=False))),
                   nyc=mean[inyc], nyc_sd=sd[inyc], core=mean[icore],
                   sys_leg_step_rms_ppb=np.sqrt(np.mean(np.square(steps))) * 1e3,
                   sys_within_leg_rms_ppb=np.sqrt(np.mean(within ** 2)) * 1e3,
                   r_within_sys_vs_Hxa=(np.corrcoef(within, hw)[0, 1] if within.std() > 1e-12 else np.nan))
        rows.append(row)
        print(f"{label:34s} NYC {row['nyc']:6.1f}±{row['nyc_sd']:4.1f} logL {ll:9.1f} DOFS {row['dofs']:5.1f} | "
              f"jump {row['jump']:5.1f} time {row['time']:5.1f} τ {row['tau_min']:6.1f} alt_f {row['alt_flight_ppb_per_km']:5.1f} "
              f"alt_g {row['alt_global_ppb_per_km']:5.1f} | step {row['sys_leg_step_rms_ppb']:5.1f} within "
              f"{row['sys_within_leg_rms_ppb']:5.1f} r(within,Hxa) {row['r_within_sys_vs_Hxa']:+.2f}", flush=True)
        return row

    p_leg = fit(["meas", "jump", "b"], {}, [0.0045, 0.025, 0.026])
    report("leg, independent", p_leg)
    lt = pd.read_csv(f"{OUT}/leg_time_correlation.csv")
    bl = lt.loc[lt.loglik.idxmax()]
    report("leg, jump + drift (best)", dict(meas=bl.meas_ppb / 1e3, b=bl.mdm_ppb / 1e3, jump=bl.jump_ppb / 1e3,
                                            drift=bl.drift_ppb / 1e3, leg_tau_min=bl.tau_min))
    best_t = None
    for tau in TAUS:
        p = fit(["meas", "time", "b"], {"tau_min": tau}, [0.0045, 0.03, 0.026])
        row = report(f"time only, τ = {tau} min", p)
        if best_t is None or row["loglik"] > best_t[0]:
            best_t = (row["loglik"], p)
    p_t = fit(["meas", "time", "b", "tau_min"], {},
              [best_t[1]["meas"], best_t[1]["time"], best_t[1]["b"], best_t[1]["tau_min"]])
    report("time only, τ fitted", p_t)
    best_tj = None
    for tau in TAUS:
        p = fit(["meas", "time", "jump", "b"], {"tau_min": tau}, [0.0045, 0.025, 0.015, 0.026])
        row = report(f"time + leg jumps, τ = {tau} min", p)
        if best_tj is None or row["loglik"] > best_tj[0]:
            best_tj = (row["loglik"], p)
    p_tj = fit(["meas", "time", "jump", "b", "tau_min"], {},
               [best_tj[1][k] for k in ("meas", "time", "jump", "b", "tau_min")])
    report("time + leg jumps, τ fitted", p_tj)
    p_ta = fit(["meas", "time", "b", "alt_f"], {"tau_min": p_t["tau_min"]},
               [p_t["meas"], p_t["time"], p_t["b"], 0.02])
    report("time + altitude slope per flight", p_ta)
    p_tg = fit(["meas", "time", "b", "alt_g"], {"tau_min": p_t["tau_min"]},
               [p_t["meas"], p_t["time"], p_t["b"], 0.02])
    report("time + altitude slope, all flights", p_tg)
    p_la = fit(["meas", "jump", "b", "alt_f"], {}, [p_leg["meas"], p_leg["jump"], p_leg["b"], 0.02])
    report("leg + altitude slope per flight", p_la)
    T = pd.DataFrame(rows)
    T["dloglik_vs_leg_independent"] = T.loglik - T.loglik.iloc[0]
    T.to_csv(f"{OUT}/receptor_time_correlation.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
