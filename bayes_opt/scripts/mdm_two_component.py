#!/usr/bin/env python3
"""Two-component MDM test from saved factors (follow-up to mdm_retune.py).

R = meas² I + a² C(short) + b² C(long): a short-range along-track term plus a
long-range (leg/flight-scale) term. Grid over (a, b) for a few (short, long)
pairs; report the max-likelihood point and its reduced χ², and the totals there.
A one-component R whose likelihood optimum sits at χ² << 1 (mdm_retune.py) is
the "structure, not magnitude" signature of TUNING.md §4; if the two-component
optimum lands near χ² = 1, the structure is the explanation.

Run from bayes_opt/:  python scripts/mdm_two_component.py
Output: figures/exclude_legs/mdm_two_component.csv
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401
from halo_oe.posthoc import FactorSolver
from mdm_retune import CONTROL, Z5_LEGS, REF

S = FactorSolver(CONTROL)
ag = S.aggregates()
eye = np.eye(S.n)
subsets = {"all legs": np.ones(S.n, bool), "drop |z|>5": ~S.leg_mask(Z5_LEGS)}

A = np.round(np.arange(0.0, 0.0251, 0.0025), 4)
B = np.round(np.arange(0.0, 0.0251, 0.0025), 4)
rows = []
for short, long_ in [(1.5, 20.0), (1.5, 40.0), (3.0, 40.0)]:
    Cs, Cl = S.mdm_correlation(short), S.mdm_correlation(long_)
    for sname, k in subsets.items():
        for a in A:
            for bb in B:
                sol = S.solve(R=REF["meas"] ** 2 * eye + a ** 2 * Cs + bb ** 2 * Cl, keep=k, aggregates=ag)
                rows.append(dict(short_km=short, long_km=long_, subset=sname, a_short=a, b_long=bb,
                                 reduced_chi2=sol.chi2, ll=sol.loglik,
                                 **{f"mean:{n}": v for n, v in zip(sol.names, sol.mean)},
                                 **{f"sd:{n}": v for n, v in zip(sol.names, sol.sd)}))
        print(f"done {short}/{long_} km {sname}", flush=True)
t = pd.DataFrame(rows); t.to_csv("figures/exclude_legs/mdm_two_component.csv", index=False)
one = pd.read_csv("figures/exclude_legs/mdm_retune_summary.csv")
print("\nmax-likelihood two-component R per subset and (short, long) pair:")
for (s, l, sub), g in t.groupby(["short_km", "long_km", "subset"], sort=False):
    r = g.loc[g.ll.idxmax()]
    best1 = one[one.subset == sub].ll_max.max()
    print(f"  {sub:11s} {s:g}+{l:g} km: a={r.a_short:.4f} b={r.b_long:.4f}  χ² {r.reduced_chi2:.3f}  "
          f"ΔlogL vs best 1-comp {r.ll - best1:+.1f} | NYC {r['mean:nyc_box:total']:.1f}±{r['sd:nyc_box:total']:.1f}  "
          f"core {r['mean:core:total']:.1f}±{r['sd:core:total']:.1f}  core ng {r['mean:core:natural_gas']:.1f}  "
          f"core ww {r['mean:core:wastewater']:.1f}")
