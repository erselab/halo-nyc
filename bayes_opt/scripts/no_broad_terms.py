#!/usr/bin/env python3
"""Solve with every broad additive background term removed (exact, from saved factors).

The M6 inversion carries three interchangeable "broad additive" terms (§36.7-36.8 and the
background sweep in scripts/background_sensitivity.py):
  (a) pre-fitted per-leg offsets inside the background b (halo_oe.background.fit_leg_offsets),
  (b) the per-flight additive offset c_f in the state (prior σ 20 ppb),
  (c) M6's jointly solved per-leg offsets, σ_L² B Bᵀ in R.
Removing one moves the flight/leg-scale shift into the others. This removes all three:
b = plane only, c_f prior σ = 0 (G = H_core S H_coreᵀ + H_buf S H_bufᵀ + R), and
R = s² I + σ_D² C_L (no leg term). σ's are refitted by maximum marginal likelihood, and the
mismatch correlation length L is profiled over 20-150 km (C_L spherical, per flight).

Removing (a) changes the data vector, so evidence is compared on the same d: M6 refitted
on the plane-only background is the baseline. Cases (M3T prior, α = 1):
  M6 control                  b with leg offsets, c_f 20 ppb, leg term, σ's of §35.2
  M6, plane-only b (refit)    b plane only, c_f 20 ppb, leg term; s, σ_L, σ_D refitted
  only c_f kept               b plane only, c_f 20 ppb, no leg term; s, σ_D refitted
  only leg term kept          b plane only, c_f 0, leg term; s, σ_L, σ_D refitted
  all off, L = 20/40/80/150   b plane only, c_f 0, no leg term; s, σ_D refitted

Run from bayes_opt/:  python scripts/no_broad_terms.py
Output: figures/background_sensitivity/no_broad_terms.csv, no_broad_terms_legs.csv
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
from m6_factor_followups import m6_params, emission_split, FLIGHT_DATA_DIR  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
CONTROL = "runs/inv_m3t_6flight"
OUT = "figures/background_sensitivity"


def main():
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    ag = S.aggregates(); names = list(ag["names"])
    core, other = emission_split(S)
    fl = v.flight[S.used]
    sd0 = v.cfg.get_float("offset", "stddev")
    same = (fl[:, None] == fl[None, :]).astype(float)
    HSH_buf = other - sd0 ** 2 * same
    ids, t = v.legs(FLIGHT_DATA_DIR)
    key = (v.flight * 1000 + ids)[S.used]
    ulegs = np.unique(key)
    B = (key[:, None] == ulegs[None, :]).astype(float)
    BB = B @ B.T
    C = {L: S.mdm_correlation(float(L)) for L in (20, 40, 80, 150)}
    eye = np.eye(S.n)
    z = np.load(SENS); sens = {k: z[k] for k in z.files}
    lat, lon, obs, Hxa = r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], r["prior_modeled"]
    b_legs, *_ = build_background(v, sens, lat, lon, obs, ids, t, **CTRL)
    b_plane, *_ = build_background(v, sens, lat, lon, obs, ids, t, **{**CTRL, "legs": False})
    d_legs = (obs - b_legs - Hxa)[S.used]
    d_plane = (obs - b_plane - Hxa)[S.used]
    assert np.allclose(d_legs, S.d)
    meas6, leg6, b6 = m6_params()

    def G_of(p, offset_sd, L):
        R = p["meas"] ** 2 * eye + p["b"] ** 2 * C[L]
        if "leg" in p:
            R = R + p["leg"] ** 2 * BB
        return core + offset_sd ** 2 * same + HSH_buf + R, R

    def solve(d, p, offset_sd, L):
        G, R = G_of(p, offset_sd, L)
        cf = cho_factor(G, lower=True, check_finite=False)
        Gd = cho_solve(cf, d, check_finite=False)
        ll = -0.5 * (d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + d.size * np.log(2 * np.pi))
        return cf, Gd, R, ll

    def fit(d, keys, offset_sd, L, x0):
        def nll(lp):
            try:
                return -solve(d, dict(zip(keys, np.exp(lp))), offset_sd, L)[3]
            except np.linalg.LinAlgError:
                return 1e12
        res = minimize(nll, np.log(x0), method="Nelder-Mead", options=dict(maxiter=300, xatol=1e-3, fatol=0.05))
        return dict(zip(keys, np.exp(res.x)))

    def report(label, d, p, offset_sd, L, d_name):
        cf, Gd, R, ll = solve(d, p, offset_sd, L)
        U = ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        res = R @ Gd                                                   # posterior residual
        # leg-mean residual z-scores under the model's own residual covariance R G⁻¹ R
        A = B / B.sum(0)
        RA = R @ A
        var = np.einsum("ij,ij->j", RA, cho_solve(cf, RA, check_finite=False))
        zleg = (A.T @ res) / np.sqrt(var)
        Ginv_R = cho_solve(cf, R, check_finite=False)
        m, s = dict(zip(names, mean)), dict(zip(names, sd))
        row = dict(case=label, data=d_name, L_km=L, offset_sd_ppb=offset_sd * 1e3,
                   meas_ppb=p["meas"] * 1e3, leg_ppb=p.get("leg", 0) * 1e3, mdm_ppb=p["b"] * 1e3,
                   loglik=ll, chi2=float(d @ Gd) / d.size, dofs=float(d.size - np.trace(Ginv_R)),
                   nyc=m["nyc_box:total"], nyc_sd=s["nyc_box:total"], nyc_gas=m["nyc_box:natural_gas"],
                   core=m["core:total"], core_sd=s["core:total"], core_gas=m["core:natural_gas"],
                   legs_z_gt3=int((np.abs(zleg) > 3).sum()),
                   leg_resid_rms_ppb=np.sqrt(np.mean((A.T @ res) ** 2)) * 1e3,
                   mean_innov_ppb=d.mean() * 1e3)
        if offset_sd > 0:
            row["flight_offsets_ppb"] = " ".join(f"{offset_sd ** 2 * Gd[fl == i].sum() * 1e3:+.1f}"
                                                 for i in range(len(v.flight_ids)))
        if "leg" in p:
            row["fitted_leg_offset_rms_ppb"] = np.sqrt(np.mean((p["leg"] ** 2 * B.T @ Gd) ** 2)) * 1e3
        print(f"{label:34s} NYC {row['nyc']:6.1f}±{row['nyc_sd']:4.1f}  core {row['core']:5.0f}  "
              f"logL {ll:9.1f}  χ² {row['chi2']:.2f}  DOFS {row['dofs']:5.1f}  legs|z|>3 {row['legs_z_gt3']:2d}  "
              f"σ: meas {row['meas_ppb']:.1f} leg {row['leg_ppb']:.1f} mdm {row['mdm_ppb']:.1f} ppb", flush=True)
        return row, A.T @ res

    rows, legres = [], {}
    p6 = dict(meas=meas6, leg=leg6, b=b6)
    row, lr = report("M6 control", d_legs, p6, sd0, 40, "b with leg offsets"); rows.append(row); legres[row["case"]] = lr
    p = fit(d_plane, ["meas", "leg", "b"], sd0, 40, [meas6, leg6, b6])
    row, lr = report("M6, plane-only b (refit)", d_plane, p, sd0, 40, "b plane only"); rows.append(row); legres[row["case"]] = lr
    p = fit(d_plane, ["meas", "b"], sd0, 40, [meas6, b6])
    row, lr = report("only c_f kept (no leg term)", d_plane, p, sd0, 40, "b plane only"); rows.append(row); legres[row["case"]] = lr
    p = fit(d_plane, ["meas", "leg", "b"], 0.0, 40, [meas6, leg6, b6])
    row, lr = report("only leg term kept (c_f = 0)", d_plane, p, 0.0, 40, "b plane only"); rows.append(row); legres[row["case"]] = lr
    for L in (20, 40, 80, 150):
        p = fit(d_plane, ["meas", "b"], 0.0, L, [meas6, b6 * 1.2])
        row, lr = report(f"all off, L = {L} km", d_plane, p, 0.0, L, "b plane only"); rows.append(row)
        legres[row["case"]] = lr
    T = pd.DataFrame(rows)
    base = T[T.case == "M6, plane-only b (refit)"].loglik.iloc[0]
    T["dloglik_vs_M6_same_d"] = np.where(T.data == "b plane only", T.loglik - base, np.nan)
    T.to_csv(f"{OUT}/no_broad_terms.csv", index=False)
    Lg = pd.DataFrame({k: np.asarray(x) * 1e3 for k, x in legres.items()})
    Lg.insert(0, "leg", ulegs % 1000); Lg.insert(0, "flight", [v.flight_ids[k // 1000] for k in ulegs])
    Lg.to_csv(f"{OUT}/no_broad_terms_legs.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.drop(columns=["data"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
