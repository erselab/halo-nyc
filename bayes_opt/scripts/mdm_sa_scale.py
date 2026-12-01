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
from scipy.linalg import cho_factor, cho_solve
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
Cl = MR.corr_matrix(lat, lon, fl, 40.0)

rows = []
for sname, k in subsets.items():
    Hk, Clk, dk, Uk = HSH[np.ix_(k, k)], Cl[np.ix_(k, k)], d_all[k], U_all[k]
    for alpha in [0.1, 0.25, 0.5, 0.75, 1.0, 1.5]:
        for meas in [0.005, 0.0075, 0.01, 0.0125]:
            for bb in np.round(np.arange(0.01, 0.0351, 0.0025), 4):
                Gk = alpha * Hk + meas ** 2 * np.eye(dk.size) + bb ** 2 * Clk
                cf = cho_factor(Gk, lower=True, check_finite=False)
                Gd = cho_solve(cf, dk, check_finite=False)
                q = float(dk @ Gd); logdet = 2 * np.log(np.diag(cf[0])).sum()
                Ua = alpha * Uk
                KU = cho_solve(cf, Ua, check_finite=False)
                mean = P["prior_mean"] + Ua.T @ Gd
                sd = np.sqrt(np.clip(alpha * P["pv"] - np.einsum("ij,ij->j", Ua, KU), 0, None))
                rows.append(dict(subset=sname, alpha_Sa=alpha, meas=meas, b_long40=bb,
                                 reduced_chi2=q / dk.size, ll=-0.5 * (q + logdet + dk.size * np.log(2 * np.pi)),
                                 **{f"mean:{n}": v for n, v in zip(P["names"], mean)},
                                 **{f"sd:{n}": v for n, v in zip(P["names"], sd)},
                                 **{f"prior_sd:{n}": v for n, v in zip(P["names"], np.sqrt(alpha * P["pv"]))}))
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
    prof = g.groupby("alpha_Sa").apply(lambda x: x.loc[x.ll.idxmax(), ["meas", "b_long40", "reduced_chi2", "ll", "mean:nyc_box:total"]])
    prof["ll"] -= prof.ll.max()
    print(prof.to_string(float_format=lambda v: f"{v:.3f}"))
