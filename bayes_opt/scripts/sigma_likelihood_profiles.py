#!/usr/bin/env python3
"""How the M6 error σ's are chosen: profiles of the log marginal likelihood.

For each M6 σ (white measurement noise s, per-leg offset σ_L, 40 km mismatch σ_D) the
log marginal likelihood is evaluated on a grid with the other two held at their fitted
values (exact re-solves from the control's saved factors):

    log p(d | σ) = −½ dᵀ G⁻¹ d  −  ½ log det G  −  (n/2) log 2π,   G = H Sₐ Hᵀ + R(σ)

The first term (data fit) rises as σ grows, because a larger R explains the misfit;
the second (complexity penalty) falls, because a broader distribution spreads its
probability thinner. The fitted σ is where the sum peaks. Reduced χ² = dᵀG⁻¹d / n is
also recorded (≈ 1 at the optimum).

Run from bayes_opt/:  python scripts/sigma_likelihood_profiles.py
Output: figures/m6/sigma_likelihood_profiles.csv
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
from m6_factor_followups import m6_params, CONTROL, FLIGHT_DATA_DIR  # noqa: E402

warnings.filterwarnings("ignore")
FACTORS = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.6]


def main():
    S = FactorSolver(CONTROL)
    meas, leg, b = m6_params()
    ids, _ = S.view.legs(FLIGHT_DATA_DIR)
    key = (S.view.flight * 1000 + ids)[S.used]
    B = (key[:, None] == np.unique(key)[None, :]).astype(float)
    parts = {"meas": np.eye(S.n), "leg": B @ B.T, "b": S.mdm_correlation(40.0)}
    best = {"meas": meas, "leg": leg, "b": b}
    d, n = S.d, S.n
    rows = []
    for name in parts:
        for f in FACTORS:
            p = dict(best); p[name] = best[name] * f
            R = sum(p[k] ** 2 * parts[k] for k in parts)
            cf = cho_factor(S.HSH + R, lower=True, check_finite=False)
            q = float(d @ cho_solve(cf, d, check_finite=False))
            logdet = 2 * np.log(np.diag(cf[0])).sum()
            rows.append(dict(sigma=name, factor=f, value_ppb=p[name] * 1e3, fit=-0.5 * q, complexity=-0.5 * logdet,
                             loglik=-0.5 * (q + logdet + n * np.log(2 * np.pi)), chi2=q / n))
            print(f"{name:5s} ×{f:4.2f}  σ {p[name] * 1e3:6.2f} ppb  logL {rows[-1]['loglik']:10.1f}  χ² {q / n:.3f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv("figures/m6/sigma_likelihood_profiles.csv", index=False)


if __name__ == "__main__":
    main()
