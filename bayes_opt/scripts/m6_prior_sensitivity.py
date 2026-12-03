#!/usr/bin/env python3
"""Prior-sensitivity tests of Fig 8 (§33-34), all under the M6 error model.

Fig 8 was made under the reference error model (10 ppb white + 25 ppb at 1.5 km). This
re-solves every row exactly from saved factors with M6's R (white + independent leg
offsets + 40 km mismatch, σ's of §35.2):
  prior inventory     M3T, EDGAR, EPA                                     (priors_m6.csv)
  prior correlation   5 km, 20 km (all categories); 20 km for natural gas only and for
                      landfill/wastewater/other only (run_prior_correlation_split.sh)  (priors_m6.csv)
  prior scale α       0.1-16, on the core emission prior only (offsets and buffer keep
                      their σ, as in m6_factor_followups.py partition)
  matched prior σ     EDGAR / EPA scaled to M3T's core-total prior σ        (priors_matched_m6.csv)
  bad legs dropped    the reference run's |z| > 5 (8) and |z| > 3 (14) legs (M6 itself flags none)
Run from bayes_opt/:  python scripts/m6_prior_sensitivity.py
Output: figures/m6/prior_sensitivity_m6.csv (group, test, prior/posterior NYC box and core
total with posterior SDs, log-likelihood where defined on the same data)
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
from m6_factor_followups import m6_pieces, emission_split, CONTROL  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "figures/m6"
ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 4.0, 16.0]
Z5 = {"20230726_1": [0, 2], "20230728_1": [0, 4, 6], "20230728_2": [0, 1], "20230809": [9]}
Z3 = {"20230726_1": [0, 1, 2, 3], "20230726_2": [7], "20230728_1": [0, 4, 5, 6], "20230728_2": [0, 1],
      "20230805": [0], "20230809": [8, 9]}


def main():
    S = FactorSolver(CONTROL)
    ag = S.aggregates(); names = list(ag["names"])
    iN, iC = names.index("nyc_box:total"), names.index("core:total")
    meas, corr = m6_pieces(S)
    R = meas ** 2 * np.eye(S.n) + corr
    core, other = emission_split(S)
    rows = []

    def solve(a=1.0, keep=None):
        k = np.ones(S.n, bool) if keep is None else keep
        G = (a * core + other + R)[np.ix_(k, k)]
        cf = cho_factor(G, lower=True, check_finite=False)
        d = S.d[k]
        Gd = cho_solve(cf, d, check_finite=False)
        U = a * ag["U"][k]
        K = cho_solve(cf, U, check_finite=False)
        mean = ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(a * ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        ll = -0.5 * (d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + d.size * np.log(2 * np.pi))
        return mean, sd, ll

    P_N, P_C = ag["prior_mean"][iN], ag["prior_mean"][iC]
    pm = pd.read_csv(f"{OUT}/priors_m6.csv").set_index("prior")
    for lab, key, grp in [("M3T", "M3T (control)", "Prior inventory"), ("EDGAR", "EDGAR", "Prior inventory"),
                          ("EPA (GEPA)", "EPA (GEPA)", "Prior inventory"),
                          ("all sectors 5 km", "M3T, prior corr. 5 km", "Prior correlation length"),
                          ("all sectors 20 km", "M3T, prior corr. 20 km", "Prior correlation length"),
                          ("natural gas 20 km only", "M3T, natural gas 20 km only",
                           "Prior correlation length"),
                          ("landfill, wastewater, other 20 km", "M3T, landfill/wastewater/other 20 km",
                           "Prior correlation length")]:
        r = pm.loc[key]
        rows.append(dict(group=grp, test=lab, prior_nyc=r["prior:nyc_box:total"], nyc=r["mean:nyc_box:total"],
                         nyc_sd=r["sd:nyc_box:total"], prior_core=r["prior:core:total"], core=r["mean:core:total"],
                         core_sd=r["sd:core:total"], loglik=r.loglik_m6))
    for a in ALPHAS:
        m, s, ll = solve(a)
        rows.append(dict(group="Prior-covariance scale α (core emissions)", test=f"α = {a:g}", prior_nyc=P_N,
                         nyc=m[iN], nyc_sd=s[iN], prior_core=P_C, core=m[iC], core_sd=s[iC], loglik=ll))
        print(f"α = {a:5g}: NYC {m[iN]:6.1f} ± {s[iN]:4.1f}, core {m[iC]:5.0f} ± {s[iC]:3.0f}, logL {ll:.1f}", flush=True)
    pq = pd.read_csv(f"{OUT}/priors_matched_m6.csv")
    for inv in ("EDGAR", "EPA (GEPA)"):
        r = pq[(pq.prior == inv) & pq.scaling.str.contains("core-total")].iloc[0]
        rows.append(dict(group="Matched prior uncertainty (core-total σ as M3T)", test=f"{inv}, α = {r.alpha:.1f}",
                         prior_nyc=r.prior_nyc, nyc=r["mean:nyc_box:total"], nyc_sd=r["sd:nyc_box:total"],
                         prior_core=r.prior_core, core=r["mean:core:total"], core_sd=r["sd:core:total"], loglik=r.loglik))
    for lab, legs in [("drop |z| > 5 (8 legs)", Z5), ("drop |z| > 3 (14 legs)", Z3)]:
        keep = ~S.leg_mask(legs)
        m, s, ll = solve(1.0, keep)
        rows.append(dict(group="Excluding the reference run's bad legs", test=lab, prior_nyc=P_N, nyc=m[iN],
                         nyc_sd=s[iN], prior_core=P_C, core=m[iC], core_sd=s[iC], loglik=np.nan,
                         n_dropped=int((~keep).sum())))
        print(f"{lab}: {(~keep).sum()} receptors dropped; NYC {m[iN]:6.1f} ± {s[iN]:4.1f}, core {m[iC]:5.0f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/prior_sensitivity_m6.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
