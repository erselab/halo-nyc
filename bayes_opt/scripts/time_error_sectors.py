#!/usr/bin/env python3
"""Sector totals under the best-fitting error model: continuous error in flight time.

Model (RESIDUAL_INVESTIGATION.md §38.4; M6_ERROR_MODEL.md §3): background = lower-envelope
plane per flight (no pre-fitted leg offsets), no per-flight offset in the state, and
    R = s² I + σ_t² K_t + σ_D² C₄₀,   K_t[i, j] = exp(−|t_i − t_j| / τ) within a flight,
with the σ's and τ fitted by maximum marginal likelihood (receptor_time_correlation.py,
"time only, τ fitted"). Exact re-solve from the control's saved factors. For comparison,
the same sector totals are written for simplified M6 on the same data (independent leg
offsets instead of the time kernel).

Run from bayes_opt/:  python scripts/time_error_sectors.py
Output: figures/m6/scale_factors_time.csv (config, region, category, prior, posterior, sd, scale)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from m6_factor_followups import emission_split, FLIGHT_DATA_DIR, CONTROL  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
BS = "figures/background_sensitivity"


def main():
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    ag = S.aggregates(); names = list(ag["names"])
    core, other = emission_split(S)
    u = S.used
    fl = v.flight[u]
    same = fl[:, None] == fl[None, :]
    HSH = core + other - v.cfg.get_float("offset", "stddev") ** 2 * same          # no per-flight offset
    ids, t = v.legs(FLIGHT_DATA_DIR)
    tu = t[u]
    key = (v.flight * 1000 + ids)[u]
    B = (key[:, None] == np.unique(key)[None, :]).astype(float)
    z = np.load(SENS); sens = {k: z[k] for k in z.files}
    b, *_ = build_background(v, sens, r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], ids, t,
                             **{**CTRL, "legs": False})
    d = (r["receptor_obs"] - b - r["prior_modeled"])[u]
    C40 = S.mdm_correlation(40.0); eye = np.eye(S.n)
    tc = pd.read_csv(f"{BS}/receptor_time_correlation.csv").set_index("case").loc["time only, τ fitted"]
    nb = pd.read_csv(f"{BS}/no_broad_terms.csv").set_index("case").loc["only leg term kept (c_f = 0)"]
    Kt = np.exp(-np.abs(tu[:, None] - tu[None, :]) / (tc.tau_min * 60.0)) * same
    Rs = {"continuous-time error": ((tc.meas ** 2) * eye + (tc.time ** 2) * Kt + (tc.b ** 2) * C40) * 1e-6,
          "M6 simplified (same data)": ((nb.meas_ppb ** 2) * eye + (nb.leg_ppb ** 2) * (B @ B.T)
                                        + (nb.mdm_ppb ** 2) * C40) * 1e-6}
    rows = []
    for cfgname, R in Rs.items():
        cf = cho_factor(HSH + R, lower=True, check_finite=False)
        Gd = cho_solve(cf, d, check_finite=False)
        U = ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        chi2 = float(d @ Gd) / d.size
        for nm, p0, m, s_ in zip(names, ag["prior_mean"], mean, sd):
            reg, cat = nm.split(":")
            rows.append(dict(config=cfgname, region=reg, category=cat, prior=p0, posterior=m, sd=s_,
                             scale=m / p0 if p0 else np.nan))
        print(f"{cfgname}: χ² {chi2:.3f}; " + ", ".join(f"{nm} {m:.1f}±{s_:.1f}" for nm, m, s_ in zip(names, mean, sd)),
              flush=True)
    pd.DataFrame(rows).to_csv("figures/m6/scale_factors_time.csv", index=False)


if __name__ == "__main__":
    main()
