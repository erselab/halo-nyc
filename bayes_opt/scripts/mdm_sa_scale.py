#!/usr/bin/env python3
"""Joint likelihood over prior-covariance scale α, measurement σ and a long-range
MDM term, from saved factors (follow-up to mdm_retune.py / mdm_two_component.py).

G = α (H Sa Hᵀ) + meas² I + b² C(40 km). Scaling Sa by α is exact from the
saved factors (W, U scale by α; prior variances by α). If the likelihood
optimum now sits at χ² ≈ 1, the χ² < 1 seen with R-only tuning was Sa (or the
measurement σ) being too large, not R's shape.

Run from bayes_opt/:  python scripts/mdm_sa_scale.py
Output: figures/exclude_legs/mdm_sa_scale.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401
from halo_oe.posthoc import FactorSolver
from mdm_retune import CONTROL, Z5_LEGS

S = FactorSolver(CONTROL)
ag = S.aggregates()
eye = np.eye(S.n)
subsets = {"all legs": np.ones(S.n, bool), "drop |z|>5": ~S.leg_mask(Z5_LEGS)}
Cl = S.mdm_correlation(40.0)

rows = []
for sname, k in subsets.items():
    for alpha in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]:
        for meas in [0.005, 0.0075, 0.01, 0.0125]:
            for bb in np.round(np.arange(0.01, 0.0351, 0.0025), 4):
                sol = S.solve(alpha=alpha, R=meas ** 2 * eye + bb ** 2 * Cl, keep=k, aggregates=ag)
                rows.append(dict(subset=sname, alpha_Sa=alpha, meas=meas, b_long40=bb,
                                 reduced_chi2=sol.chi2, ll=sol.loglik,
                                 **{f"mean:{n}": v for n, v in zip(sol.names, sol.mean)},
                                 **{f"sd:{n}": v for n, v in zip(sol.names, sol.sd)},
                                 **{f"prior_sd:{n}": v for n, v in zip(sol.names, np.sqrt(alpha * ag["prior_var"]))}))
        print(f"done {sname} alpha {alpha}", flush=True)
t = pd.DataFrame(rows); t.to_csv("figures/exclude_legs/mdm_sa_scale.csv", index=False)
print()
for sname, g in t.groupby("subset", sort=False):
    r = g.loc[g.ll.idxmax()]
    ref = g[(g.alpha_Sa == 1.0) & (g.meas == 0.01)]; r1 = ref.loc[ref.ll.idxmax()]
    print(f"{sname}: ML at α={r.alpha_Sa}, meas={r.meas}, b40={r.b_long40}: χ² {r.reduced_chi2:.3f}, "
          f"ΔlogL vs α=1/meas=0.01 best {r.ll - r1.ll:+.1f}")
    for q in ["nyc_box:total", "nyc_box:natural_gas", "nyc_box:wastewater", "core:total",
              "core:natural_gas", "core:landfill", "core:wastewater"]:
        print(f"   {q:20s} prior {r['prior_sd:' + q]:.1f} sd -> post {r['mean:' + q]:.1f} ± {r['sd:' + q]:.1f}")
    # profile: best ll per alpha
    prof = g.loc[g.groupby("alpha_Sa").ll.idxmax(), ["alpha_Sa", "meas", "b_long40", "reduced_chi2", "ll", "mean:nyc_box:total"]].set_index("alpha_Sa")
    prof["ll"] -= prof.ll.max()
    print(prof.to_string(float_format=lambda v: f"{v:.3f}"))
