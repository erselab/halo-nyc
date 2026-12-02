#!/usr/bin/env python3
"""Time-correlated leg offsets in the observation-error covariance (exact re-solves).

Base model (the simplest one supported by the ablation, BACKGROUND_ABLATION.md §4):
background b = lower-envelope plane per flight (no pre-fitted leg offsets), no per-flight
offset in the state, and
    R = s² I + B Σ_ℓ Bᵀ + σ_D² C₄₀
where B is the receptor-to-leg incidence matrix. The independent-leg model has
Σ_ℓ = σ_L² I. Here the leg offsets are allowed to be correlated in time within a flight:
    Σ_ℓ[k, m] = σ_J² δ_km + σ_T² exp(−|t_k − t_m| / τ)   (same flight; 0 across flights)
with t_k the leg's mean time. σ_J is an independent per-leg jump, σ_T a slow drift.
Cases (σ's refitted by maximum marginal likelihood; same data vector throughout):
  independent      σ_T = 0                       (reference: "leg term only, c_f = 0")
  drift only, τ    σ_J = 0, τ profiled over 5-240 min
  jump + drift, τ  both, τ profiled
  jump + drift     τ fitted too
Per-leg offsets and their posterior SDs are written for the independent and best cases.

Run from bayes_opt/:  python scripts/leg_time_correlation.py
Outputs: figures/background_sensitivity/leg_time_correlation.csv, leg_time_correlation_legs.csv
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
from m6_factor_followups import emission_split, FLIGHT_DATA_DIR  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
CONTROL = "runs/inv_m3t_6flight"
OUT = "figures/background_sensitivity"
TAUS_MIN = [5, 10, 20, 40, 80, 240]


def main():
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    ag = S.aggregates(); names = list(ag["names"])
    inyc, icore, igas = names.index("nyc_box:total"), names.index("core:total"), names.index("nyc_box:natural_gas")
    core, other = emission_split(S)
    fl = v.flight[S.used]
    sd0 = v.cfg.get_float("offset", "stddev")
    HSH = core + other - sd0 ** 2 * (fl[:, None] == fl[None, :])     # per-flight offset removed
    ids, t = v.legs(FLIGHT_DATA_DIR)
    key = (v.flight * 1000 + ids)[S.used]
    ulegs = np.unique(key)
    B = (key[:, None] == ulegs[None, :]).astype(float)
    tl = np.array([t[S.used][key == k].mean() for k in ulegs])        # leg mean time (s)
    fleg = ulegs // 1000
    same_f = (fleg[:, None] == fleg[None, :]).astype(float)
    dt = np.abs(tl[:, None] - tl[None, :])
    C40 = S.mdm_correlation(40.0)
    eye = np.eye(S.n)
    z = np.load(SENS); sens = {k: z[k] for k in z.files}
    b, *_ = build_background(v, sens, r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], ids, t,
                             **{**CTRL, "legs": False})
    d = (r["receptor_obs"] - b - r["prior_modeled"])[S.used]

    def sigma_leg(p):
        Sl = p.get("jump", 0.0) ** 2 * np.eye(len(ulegs))
        if p.get("drift", 0.0) > 0:
            Sl = Sl + p["drift"] ** 2 * np.exp(-dt / (p["tau_min"] * 60.0)) * same_f
        return Sl

    def R_of(p):
        return p["meas"] ** 2 * eye + B @ sigma_leg(p) @ B.T + p["b"] ** 2 * C40

    def loglik(p):
        cf = cho_factor(HSH + R_of(p), lower=True, check_finite=False)
        Gd = cho_solve(cf, d, check_finite=False)
        return -0.5 * (d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + d.size * np.log(2 * np.pi)), cf, Gd

    def fit(free, fixed, x0):
        def nll(lp):
            try:
                return -loglik({**fixed, **dict(zip(free, np.exp(lp)))})[0]
            except np.linalg.LinAlgError:
                return 1e12
        res = minimize(nll, np.log(x0), method="Nelder-Mead",
                       options=dict(maxiter=60 * len(free), xatol=2e-3, fatol=0.05))
        return {**fixed, **dict(zip(free, np.exp(res.x)))}

    def report(label, p, legs_out=False):
        ll, cf, Gd = loglik(p)
        R = R_of(p)
        U = ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        dofs = float(d.size - np.trace(cho_solve(cf, R, check_finite=False)))
        Sl = sigma_leg(p)
        lhat = Sl @ B.T @ Gd                                            # posterior mean leg offsets
        SB = B @ Sl                                                     # n x legs
        lvar = np.diag(Sl) - np.einsum("ij,ij->j", SB, cho_solve(cf, SB, check_finite=False))
        res = R @ Gd
        A = B / B.sum(0)
        RA = R @ A
        zleg = (A.T @ res) / np.sqrt(np.einsum("ij,ij->j", RA, cho_solve(cf, RA, check_finite=False)))
        # how much of the leg-to-leg difference between consecutive legs is absorbed by the offsets
        o = np.lexsort((tl, fleg))
        cons = [(o[i], o[i + 1]) for i in range(len(o) - 1) if fleg[o[i]] == fleg[o[i + 1]]]
        dleg = np.array([lhat[j] - lhat[i] for i, j in cons])
        row = dict(case=label, tau_min=p.get("tau_min", np.nan), meas_ppb=p["meas"] * 1e3,
                   jump_ppb=p.get("jump", 0) * 1e3, drift_ppb=p.get("drift", 0) * 1e3, mdm_ppb=p["b"] * 1e3,
                   loglik=ll, dofs=dofs, chi2=float(d @ Gd) / d.size,
                   nyc=mean[inyc], nyc_sd=sd[inyc], nyc_gas=mean[igas], core=mean[icore], core_sd=sd[icore],
                   legs_z_gt3=int((np.abs(zleg) > 3).sum()),
                   leg_offset_rms_ppb=np.sqrt(np.mean(lhat ** 2)) * 1e3,
                   leg_offset_sd_median_ppb=np.median(np.sqrt(np.clip(lvar, 0, None))) * 1e3,
                   consecutive_leg_jump_rms_ppb=np.sqrt(np.mean(dleg ** 2)) * 1e3)
        print(f"{label:30s} NYC {row['nyc']:6.1f}±{row['nyc_sd']:4.1f} core {row['core']:5.0f} logL {ll:9.1f} "
              f"DOFS {dofs:5.1f} legs|z|>3 {row['legs_z_gt3']:2d} | jump {row['jump_ppb']:5.1f} drift "
              f"{row['drift_ppb']:5.1f} τ {row['tau_min']:6.1f} min, meas {row['meas_ppb']:.1f}, 40 km {row['mdm_ppb']:.1f}",
              flush=True)
        legs = None
        if legs_out:
            legs = pd.DataFrame(dict(flight=[v.flight_ids[k] for k in fleg], leg=ulegs % 1000, t_mid_h=tl / 3600,
                                     offset_ppb=lhat * 1e3, offset_sd_ppb=np.sqrt(np.clip(lvar, 0, None)) * 1e3,
                                     z_leg=zleg, case=label))
        return row, legs

    rows, legtabs = [], []
    p_ind = fit(["meas", "jump", "b"], {}, [0.0045, 0.025, 0.026])
    row, L = report("independent", p_ind, True); rows.append(row); legtabs.append(L)
    for tau in TAUS_MIN:
        p = fit(["meas", "drift", "b"], {"tau_min": tau}, [0.0045, 0.03, 0.026])
        row, _ = report(f"drift only, τ = {tau} min", p); rows.append(row)
    best_mix = None
    for tau in TAUS_MIN:
        p = fit(["meas", "jump", "drift", "b"], {"tau_min": tau}, [p_ind["meas"], p_ind["jump"] * 0.7, 0.02, p_ind["b"]])
        row, _ = report(f"jump + drift, τ = {tau} min", p); rows.append(row)
        if best_mix is None or row["loglik"] > best_mix[0]:
            best_mix = (row["loglik"], p)
    p = fit(["meas", "jump", "drift", "b", "tau_min"], {},
            [best_mix[1]["meas"], best_mix[1]["jump"], best_mix[1]["drift"], best_mix[1]["b"], best_mix[1]["tau_min"]])
    row, L = report("jump + drift, τ fitted", p, True); rows.append(row); legtabs.append(L)
    T = pd.DataFrame(rows)
    T["dloglik_vs_independent"] = T.loglik - T.loglik.iloc[0]
    T.to_csv(f"{OUT}/leg_time_correlation.csv", index=False)
    pd.concat(legtabs).to_csv(f"{OUT}/leg_time_correlation_legs.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
