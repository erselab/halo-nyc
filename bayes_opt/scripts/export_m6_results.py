#!/usr/bin/env python3
"""Export the M6 error-model results the presentation figures need (§35.2).

M6 = measurement + jointly solved per-leg offsets + 40 km along-track mismatch,
prior-covariance scale α = 1, σ's from the maximum-likelihood fit in
figures/leg_structure/leg_error_structure_M0M2M6M7.csv. Everything is an exact
re-solve from the control bundle's saved factors (halo_oe.posthoc.FactorSolver).

Writes figures/m6/:
  receptors_m6.csv         the reference receptor table (footprint_land_water_fractions.csv)
                           with post_resid = M6 posterior residual (R G⁻¹ d) and
                           bg_offset = fixed background leg offset + M6 joint leg offset;
                           the reference values are kept as post_resid_ref / bg_offset_ref
  scale_factors_m6.csv     core-domain category scale factors (and totals ± σ) for
                           the reference R, M6, and M6 with >20% water footprints excluded
  water_exclusion_m6.csv   per-flight residual RMS (and n) under M6, all receptors vs
                           water > 20% excluded (re-solved without them)
  nyc_box_m6.csv           NYC-box and core totals for M0, M1, M6, M7

Run from bayes_opt/:  python scripts/export_m6_results.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
FLIGHT_DATA_DIR = "/scratch/scrowel3_lab/halo-nyc/flight_data"
LEGCSV = "figures/leg_structure/leg_error_structure_M0M2M6M7.csv"
ALLCSV = "figures/leg_structure/leg_error_structure.csv"
RECEPTORS = "figures/footprint_land_water_fractions.csv"
OUT = "figures/m6"
WATER_THRESHOLD = 0.2
CATS = ["natural_gas", "landfill", "wastewater", "other", "total"]


def main():
    os.makedirs(OUT, exist_ok=True)
    S = FactorSolver(CONTROL)
    assert S.used.all()
    ag = S.aggregates()
    p = pd.read_csv(LEGCSV).set_index(pd.read_csv(LEGCSV).model.str.split().str[0]).loc["M6"]
    meas, leg, b = p["p:meas"], p["p:leg"], p["p:b"]
    ids, _ = S.view.legs(FLIGHT_DATA_DIR)
    key = S.view.flight * 1000 + ids
    legs = np.unique(key)
    B = (key[:, None] == legs[None, :]).astype(float)
    R6 = meas ** 2 * np.eye(S.n) + leg ** 2 * (B @ B.T) + b ** 2 * S.mdm_correlation(40.0)
    sol = S.solve(R=R6, aggregates=ag, residuals=True)
    ref = S.solve(aggregates=ag, residuals=True)
    nyc = dict(zip(sol.names, sol.mean))["nyc_box:total"]
    print(f"M6: χ² {sol.chi2:.3f}, DOFS {sol.dofs:.2f}, NYC box {nyc:.2f} (table: {p['mean:nyc_box:total']:.2f})")
    joint = leg ** 2 * (B.T @ sol.Gd)                     # posterior mean of the extra leg offsets
    joint_rec = B @ joint

    # receptor table, aligned to bundle order (flight, receptor index within flight)
    d = pd.read_csv(RECEPTORS)
    order = []
    for i, fid in enumerate(S.view.flight_ids):
        n_f = int((S.view.flight == i).sum())
        sub = d[d.fid == fid].sort_values("receptor_idx")
        assert len(sub) == n_f and (sub.receptor_idx.values == np.arange(n_f)).all(), fid
        order.append(sub.index.values)
    order = np.concatenate(order)
    d = d.loc[order].reset_index(drop=True)
    chk = np.abs(d.post_resid.values - ref.residual).max()
    print(f"check: reference receptor table vs control residual (R G⁻¹ d): max |diff| {chk:.2e} ppm")
    d["post_resid_ref"] = d.post_resid
    d["bg_offset_ref"] = d.bg_offset
    d["post_resid"] = sol.residual
    d["joint_leg_offset"] = joint_rec
    d["bg_offset"] = d.bg_offset_ref + joint_rec
    d.to_csv(f"{OUT}/receptors_m6.csv", index=False)

    # water exclusion under M6
    keep = d.water_frac.values <= WATER_THRESHOLD
    solw = S.solve(R=R6, keep=keep, aggregates=ag, residuals=True)
    rw = np.full(S.n, np.nan); rw[keep] = solw.residual
    rows = []
    for i, fid in enumerate(S.view.flight_ids):
        m = S.view.flight == i
        rows.append(dict(fid=fid, rms_all=np.sqrt(np.mean(sol.residual[m] ** 2)), n_all=int(m.sum()),
                         rms_excl=np.sqrt(np.nanmean(rw[m] ** 2)), n_excl=int((m & keep).sum())))
    pd.DataFrame(rows).to_csv(f"{OUT}/water_exclusion_m6.csv", index=False)

    # core scale factors: reference R, M6, M6 water-excluded
    pm = dict(zip(ag["names"], ag["prior_mean"]))
    sf = []
    for lab, s in (("reference", ref), ("M6", sol), ("M6, water > 20% excluded", solw)):
        mm, ss = dict(zip(s.names, s.mean)), dict(zip(s.names, s.sd))
        for c in CATS:
            q = f"core:{c}"
            sf.append(dict(config=lab, category=c, prior=pm[q], posterior=mm[q], sd=ss[q], scale=mm[q] / pm[q]))
    pd.DataFrame(sf).to_csv(f"{OUT}/scale_factors_m6.csv", index=False)

    # NYC box / core totals by error model
    a = pd.read_csv(ALLCSV); b2 = pd.read_csv(LEGCSV)
    t = pd.concat([a, b2[b2.model.str.startswith(("M6", "M7"))]], ignore_index=True)
    t["id"] = t.model.str.split().str[0]
    t = t[t.id.isin(["M0", "M1", "M6", "M7"])]
    t[["id", "model", "d_loglik", "chi2", "mean:nyc_box:total", "sd:nyc_box:total", "mean:core:total",
       "sd:core:total"]].to_csv(f"{OUT}/nyc_box_m6.csv", index=False)
    print(pd.DataFrame(sf).pivot(index="category", columns="config", values="scale").round(3).to_string())
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print(f"wrote {OUT}/")


if __name__ == "__main__":
    main()
