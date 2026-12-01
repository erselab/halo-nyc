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
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import aggregate_information as AI
import mdm_retune as MR
from halo_oe.obs_error import build_obs_error_covariance

P = AI.prepare(AI.CONTROL)
b = P["b"]; d_all, U_all = P["d"], P["U"]
Lt = np.tril(P["L"]); G = Lt @ Lt.T; del Lt
lat = np.asarray(b.receptors["receptor_lat"], float); lon = np.asarray(b.receptors["receptor_lon"], float)
fl = b.receptors["receptor_flight"].astype(int)
R_old = np.zeros_like(G)
for f in np.unique(fl):
    m = np.flatnonzero(fl == f)
    R_old[np.ix_(m, m)] = build_obs_error_covariance(lat[m], lon[m], b.cfg).matrix.toarray()
HSH = G - R_old; del G, R_old
_, ids = AI.leg_ids_all(b)
drop = np.zeros(fl.size, bool)
for fid, legs in AI.Z5_LEGS.items():
    drop |= (fl == b.flight_ids.index(fid)) & np.isin(ids, legs)
subsets = {"all legs": np.ones(fl.size, bool), "drop |z|>5": ~drop}

A = np.round(np.arange(0.0, 0.0251, 0.0025), 4)
B = np.round(np.arange(0.0, 0.0251, 0.0025), 4)
rows = []
for short, long_ in [(1.5, 20.0), (1.5, 40.0), (3.0, 40.0)]:
    Cs, Cl = MR.corr_matrix(lat, lon, fl, short), MR.corr_matrix(lat, lon, fl, long_)
    for sname, k in subsets.items():
        Hk, Csk, Clk, dk, Uk = HSH[np.ix_(k, k)], Cs[np.ix_(k, k)], Cl[np.ix_(k, k)], d_all[k], U_all[k]
        for a in A:
            for bb in B:
                Gk = Hk + MR.REF["meas"] ** 2 * np.eye(dk.size) + a ** 2 * Csk + bb ** 2 * Clk
                from scipy.linalg import cho_factor, cho_solve
                cf = cho_factor(Gk, lower=True, check_finite=False)
                Gd = cho_solve(cf, dk, check_finite=False)
                q = float(dk @ Gd); logdet = 2 * np.log(np.diag(cf[0])).sum()
                KU = cho_solve(cf, Uk, check_finite=False)
                mean = P["prior_mean"] + Uk.T @ Gd
                sd = np.sqrt(np.clip(P["pv"] - np.einsum("ij,ij->j", Uk, KU), 0, None))
                rows.append(dict(short_km=short, long_km=long_, subset=sname, a_short=a, b_long=bb,
                                 reduced_chi2=q / dk.size,
                                 ll=-0.5 * (q + logdet + dk.size * np.log(2 * np.pi)),
                                 **{f"mean:{n}": v for n, v in zip(P["names"], mean)},
                                 **{f"sd:{n}": v for n, v in zip(P["names"], sd)}))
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
