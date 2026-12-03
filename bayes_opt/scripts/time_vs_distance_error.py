#!/usr/bin/env python3
"""Robustness of the continuous-in-time error term (receptor_time_correlation.py).

A rough exponential-in-time error beat leg-tied offsets by +1,649 log L. Within a leg,
time and along-track distance are interchangeable, so the time kernel could be an
instrument drift (2c) or along-track transport / representation error. Two checks, on
the same data (plane-only background, no per-flight offset; R = s² I + term + σ_D² C₄₀):

1. Kernel metric. The same exponential kernel in
     time            K = exp(−|t_i − t_j| / τ)                (receptor_time_correlation.py)
     along-track     K = exp(−|s_i − s_j| / ℓ), s = cumulative track distance per flight
     2-D distance    K = exp(−‖x_i − x_j‖ / ℓ), receptor separation in km (also correlates
                     receptors on neighbouring parallel legs)
   (all within a flight). They differ only across turns / gaps and between legs.
2. Flux-gradient retention (Table 2): the posterior flux increment in observation space,
   H(x̂ − x_a) = HSH G⁻¹ d, regressed on each leg's linear ramp, compared with the M2
   model (white + 1.5 km mismatch + independent leg offsets) refitted on the same data.
   "kept vs M2" < 1 means the error term takes over along-leg flux gradients.

Run from bayes_opt/:  python scripts/time_vs_distance_error.py
Output: figures/background_sensitivity/time_vs_distance_error.csv
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from halo_oe.obs_error import receptors_to_km  # noqa: E402
from m6_factor_followups import emission_split, FLIGHT_DATA_DIR  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
CONTROL = "runs/inv_m3t_6flight"
OUT = "figures/background_sensitivity"


def main():
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    ag = S.aggregates(); names = list(ag["names"])
    iN, iC = names.index("nyc_box:total"), names.index("core:total")
    core, other = emission_split(S)
    u = S.used
    fl = v.flight[u]
    same = fl[:, None] == fl[None, :]
    HSH = core + other - v.cfg.get_float("offset", "stddev") ** 2 * same
    ids, t = v.legs(FLIGHT_DATA_DIR)
    key = (v.flight * 1000 + ids)[u]
    legs = np.unique(key)
    B = (key[:, None] == legs[None, :]).astype(float)
    BB = B @ B.T
    tu = t[u]
    lat, lon = r["receptor_lat"][u], r["receptor_lon"][u]
    # along-leg ramp (-1..1) per leg, as in leg_error_structure.py
    T = np.zeros_like(B)
    for j, k in enumerate(legs):
        m = key == k
        tc = tu[m] - tu[m].mean()
        T[m, j] = tc / max(np.abs(tc).max(), 1e-9)
    # coordinates per flight: time (s), cumulative along-track distance (km), local xy (km)
    s_track = np.zeros(S.n); xy = np.zeros((S.n, 2))
    for f in np.unique(fl):
        m = np.flatnonzero(fl == f)
        o = m[np.argsort(tu[m], kind="stable")]
        p = receptors_to_km(lat[o], lon[o])
        s_track[o] = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        xy[m] = receptors_to_km(lat[m], lon[m])
    D = {"time": np.abs(tu[:, None] - tu[None, :]) / 60.0,                       # minutes
         "along-track": np.abs(s_track[:, None] - s_track[None, :]),             # km
         "2-D distance": np.hypot(xy[:, None, 0] - xy[None, :, 0], xy[:, None, 1] - xy[None, :, 1])}
    for k in D:
        D[k] = np.where(same, D[k], np.inf)                                       # 0 across flights
    C40, C15 = S.mdm_correlation(40.0), S.mdm_correlation(1.5)
    eye = np.eye(S.n)
    z = np.load(SENS); sens = {k: z[k] for k in z.files}
    b, *_ = build_background(v, sens, r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], ids, t,
                             **{**CTRL, "legs": False})
    d = (r["receptor_obs"] - b - r["prior_modeled"])[u]
    gap = np.diff(np.sort(tu))
    print(f"n = {S.n}; speed ~{np.median(np.diff(np.sort(s_track[fl == 0])) / np.diff(np.sort(tu[fl == 0])) * 3600):.0f} km/h; "
          f"turn gaps > 60 s: {(gap > 60).sum()}", flush=True)

    def R_of(p):
        R = p["meas"] ** 2 * eye
        if "b" in p: R = R + p["b"] ** 2 * C40
        if "a" in p: R = R + p["a"] ** 2 * C15
        if "leg" in p: R = R + p["leg"] ** 2 * BB
        if "sig" in p: R = R + p["sig"] ** 2 * np.exp(-D[p["kind"]] / p["len"])
        return R

    def solve(p):
        R = R_of(p)
        cf = cho_factor(HSH + R, lower=True, check_finite=False)
        Gd = cho_solve(cf, d, check_finite=False)
        ll = -0.5 * (d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + d.size * np.log(2 * np.pi))
        return ll, cf, Gd, R

    def fit(free, fixed, x0):
        def nll(lp):
            try:
                return -solve({**fixed, **dict(zip(free, np.exp(lp)))})[0]
            except np.linalg.LinAlgError:
                return 1e12
        res = minimize(nll, np.log(x0), method="Nelder-Mead", options=dict(maxiter=60 * len(free), xatol=2e-3, fatol=0.05))
        return {**fixed, **dict(zip(free, np.exp(res.x)))}

    rows, slopes = [], {}

    def report(label, p):
        ll, cf, Gd, R = solve(p)
        U = ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        dx = HSH @ Gd                                                    # flux increment, obs space
        slopes[label] = (T * dx[:, None]).sum(0) / (T ** 2).sum(0)       # ppm at leg end
        rows.append(dict(model=label, kind=p.get("kind", ""), length=p.get("len", np.nan),
                         meas_ppb=p["meas"] * 1e3, term_ppb=p.get("sig", 0) * 1e3, mdm40_ppb=p.get("b", 0) * 1e3,
                         mdm15_ppb=p.get("a", 0) * 1e3, leg_ppb=p.get("leg", 0) * 1e3, loglik=ll,
                         dofs=float(d.size - np.trace(cho_solve(cf, R, check_finite=False))),
                         nyc=mean[iN], nyc_sd=sd[iN], core=mean[iC],
                         flux_slope_rms_ppb=np.sqrt(np.mean(slopes[label] ** 2)) * 1e3))
        print(f"{label:34s} logL {ll:9.1f} NYC {mean[iN]:6.1f}±{sd[iN]:4.1f} len {p.get('len', np.nan):7.2f} "
              f"σ {p.get('sig', 0) * 1e3:6.1f} meas {p['meas'] * 1e3:.2f} 40km {p.get('b', 0) * 1e3:.1f}", flush=True)

    p_m2 = fit(["meas", "a", "leg"], {}, [0.0044, 0.019, 0.0147])
    report("M2: white + 1.5 km + legs", p_m2)
    p_leg = fit(["meas", "leg", "b"], {}, [0.0045, 0.025, 0.026])
    report("legs + 40 km (simplified M6)", p_leg)
    tc = pd.read_csv(f"{OUT}/receptor_time_correlation.csv").set_index("case").loc["time only, τ fitted"]
    x0 = [tc.meas / 1e3, tc.time / 1e3, tc.b / 1e3]
    p_t = fit(["meas", "sig", "b", "len"], {"kind": "time"}, x0 + [tc.tau_min])
    report("time kernel + 40 km", p_t)
    speed_km_min = np.median(np.diff(np.sort(s_track[fl == 0])) / np.diff(np.sort(tu[fl == 0])) * 60)
    for kind in ("along-track", "2-D distance"):
        p = fit(["meas", "sig", "b", "len"], {"kind": kind}, x0 + [tc.tau_min * speed_km_min])
        report(f"{kind} kernel + 40 km", p)
    T_ = pd.DataFrame(rows)
    base = slopes["M2: white + 1.5 km + legs"]
    T_["flux_gradient_kept_vs_M2"] = [float(slopes[m] @ base / (base @ base)) for m in T_.model]
    T_["flux_slope_r_vs_M2"] = [float(np.corrcoef(slopes[m], base)[0, 1]) for m in T_.model]
    T_["dloglik_vs_time"] = T_.loglik - T_.loc[T_.model == "time kernel + 40 km", "loglik"].iloc[0]
    T_.to_csv(f"{OUT}/time_vs_distance_error.csv", index=False)
    pd.set_option("display.width", 250)
    print(T_.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
