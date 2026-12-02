#!/usr/bin/env python3
"""Sensitivity of the HALO background (and the M6 posterior) to the plane-fitting choices.

The control background per flight (halo_oe.background.receptor_background) is
  1. eligible receptors: the lowest ``q_s`` (0.5) of a domain-sensitivity metric
     (unweighted Jacobian row sum over the core);
  2. a degree-``deg`` (1) polynomial in (lat, lon) fitted to the lower envelope of the
     eligible receptors: iterated ``n_iter`` (5) times, each refit using the eligible
     receptors whose residual from the current surface is in the lowest ``q_e`` (0.25)
     of the eligible set (not cumulative: the envelope is always q_e·q_s of the flight);
  3. optional per-leg offsets: each leg's q_e-quantile of (obs − plane) over its
     eligible receptors, smoothed across legs by a time GP (fit_leg_offsets).
This rebuilds the background for every combination of
  metric   uniform_core (control) | prior_core | prior_total   (prior-weighted = Σ H_ij f_j,
           f = M3T prior; "total" includes buffer and out-of-domain cells)
  q_s      0.3, 0.5, 0.7, 1.0 (1.0 = every receptor eligible)
  deg      0 (constant), 1 (plane), 2 (quadratic)
  q_e      0.1, 0.25, 0.5
  legs     pre-fitted leg offsets on | off
and re-solves M6 exactly from the control's saved factors with d = (obs − b) − H xa
(R, Sa, H fixed; M6 σ's held at their control values; the per-flight offset and the M6
leg term stay in the solve). The replica is checked against the saved background.

Run from bayes_opt/ (after scripts/prior_weighted_sensitivity.py):
    python scripts/background_sensitivity.py
Outputs (figures/background_sensitivity/): variants.csv (one row per variant),
legs_<variant>.csv for the one-at-a-time variants, background_sensitivity.png/.pdf
"""
import itertools
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from halo_oe.background import fit_lower_envelope_surface, fit_leg_offsets  # noqa: E402
from m6_factor_followups import m6_pieces, FLIGHT_DATA_DIR  # noqa: E402

warnings.filterwarnings("ignore")
CONTROL = "runs/inv_m3t_6flight"
OUT = "figures/background_sensitivity"
SENS = f"{CONTROL}/domain_sensitivity_weighted.npz"
CTRL = dict(metric="uniform_core", q_s=0.5, deg=1, q_e=0.25, legs=True)
GRID = dict(metric=["uniform_core", "prior_core", "prior_total"], q_s=[0.3, 0.5, 0.7, 1.0],
            deg=[0, 1, 2], q_e=[0.1, 0.25, 0.5], legs=[True, False])


def build_background(v, sens, lat, lon, obs, ids, t, metric, q_s, deg, q_e, legs, n_iter=5):
    cfg = v.cfg
    b = np.full(obs.size, np.nan); off = np.zeros(obs.size)
    elig = np.zeros(obs.size, bool); env = np.zeros(obs.size, bool)
    for i, fid in enumerate(v.flight_ids):
        m = np.flatnonzero(v.flight == i)
        s = sens[f"{fid}:{metric}"]
        fm = s <= np.quantile(s, q_s) if q_s < 1 else np.ones(m.size, bool)
        c, D, keep = fit_lower_envelope_surface(lat[m], lon[m], obs[m], degree=deg, quantile=q_e,
                                                n_iter=n_iter, fit_mask=fm, return_keep=True)
        plane = D @ c
        o = np.zeros(m.size)
        if legs:
            o = fit_leg_offsets(obs[m], plane, ids[m], t[m], fit_mask=fm, quantile=q_e,
                                prior_stddev=cfg.get_float("background", "leg_offset_stddev", default=0.05),
                                correlation_time_s=cfg.get_float("background", "leg_correlation_time_s",
                                                                 default=600.0),
                                noise_stddev=cfg.get_float("background", "leg_offset_noise_stddev", default=0.02),
                                min_reliable_points=cfg.get_int("background", "leg_min_reliable_points",
                                                                default=15))
        b[m] = plane + o; off[m] = o; elig[m] = fm; env[m] = keep
    return b, off, elig, env


def name(p):
    return (f"{p['metric']}|q_s={p['q_s']:g}|deg={p['deg']}|q_e={p['q_e']:g}|"
            f"legs={'on' if p['legs'] else 'off'}")


def main():
    os.makedirs(OUT, exist_ok=True)
    S = FactorSolver(CONTROL); v = S.view; r = v.receptors
    z = np.load(SENS)
    sens = {k: z[k] for k in z.files}
    # sanity: the saved sensitivity equals the recomputed uniform core sum
    old = np.load(f"{CONTROL}/domain_sensitivity.npz")
    for fid in v.flight_ids:
        assert np.allclose(old[fid], sens[f"{fid}:uniform_core"], rtol=1e-6), fid
    lat, lon, obs = r["receptor_lat"], r["receptor_lon"], r["receptor_obs"]
    ids, t = v.legs(FLIGHT_DATA_DIR)
    used = S.used
    Hxa = r["prior_modeled"]
    meas, corr = m6_pieces(S)
    R = meas ** 2 * np.eye(S.n) + corr
    ag = S.aggregates()
    names = list(ag["names"]); inyc = names.index("nyc_box:total"); icore = names.index("core:total")

    b0, *_ = build_background(v, sens, lat, lon, obs, ids, t, **CTRL)
    err = np.nanmax(np.abs(b0 - r["receptor_background"])) * 1e3
    print(f"replica vs saved background: max |diff| {err:.3g} ppb")
    assert err < 0.01
    assert np.allclose((obs - b0 - Hxa)[used], S.d, atol=1e-8)

    key_leg = v.flight * 1000 + ids
    rows = []
    combos = [dict(zip(GRID, vals)) for vals in itertools.product(*GRID.values())]
    oat = {name(CTRL)} | {name({**CTRL, k: val}) for k in GRID for val in GRID[k]}
    for p in combos:
        b, off, elig, env = build_background(v, sens, lat, lon, obs, ids, t, **p)
        d = (obs - b - Hxa)[used]
        S.d = d
        sol = S.solve(R=R, aggregates=ag, residuals=True)
        enh = (obs - b) * 1e3
        resid = np.full(obs.size, np.nan); resid[used] = sol.residual * 1e3
        L = pd.DataFrame(dict(k=key_leg, off=off * 1e3, innov=(obs - b - Hxa) * 1e3, resid=resid,
                              elig=elig)).groupby("k").agg(off=("off", "mean"), innov=("innov", "mean"),
                                                            resid=("resid", "mean"), n_elig=("elig", "sum"))
        row = dict(variant=name(p), **p, oat=name(p) in oat,
                   nyc_box=sol.mean[inyc], nyc_box_sd=sol.sd[inyc], core=sol.mean[icore], core_sd=sol.sd[icore],
                   chi2=sol.chi2, dofs=sol.dofs,
                   mean_bg_shift_ppb=np.mean((b - b0)[used]) * 1e3,
                   rms_bg_shift_ppb=np.sqrt(np.mean(((b - b0)[used]) ** 2)) * 1e3,
                   mean_enh_ppb=np.mean(enh[used]), frac_enh_neg=np.mean(enh[used] < 0),
                   mean_innov_ppb=np.mean(d) * 1e3,
                   n_envelope=int(env.sum()), frac_envelope=env.mean(),
                   leg_offset_abs_mean=L.off.abs().mean(), leg_offset_max=L.off.max(),
                   leg_resid_rms=np.sqrt(np.nanmean(L.resid ** 2)),
                   r_legoff_legresid=np.corrcoef(L.off, L.resid)[0, 1] if L.off.std() > 0 else np.nan)
        for i, fid in enumerate(v.flight_ids):
            m = (v.flight == i)[used]
            row[f"bg_shift_{fid}"] = np.mean((b - b0)[used][m]) * 1e3
        rows.append(row)
        if name(p) in oat:
            L.assign(flight=[v.flight_ids[k // 1000] for k in L.index], leg=L.index % 1000).to_csv(
                f"{OUT}/legs_{name(p).replace('|', '_').replace('=', '')}.csv")
        print(f"{name(p):55s} NYC {sol.mean[inyc]:6.1f}±{sol.sd[inyc]:4.1f}  χ² {sol.chi2:.2f}  "
              f"bg shift {row['mean_bg_shift_ppb']:+5.1f}  |leg off| {row['leg_offset_abs_mean']:5.1f}", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(f"{OUT}/variants.csv", index=False)
    print(f"\nwrote {OUT}/variants.csv ({len(T)} variants)")


if __name__ == "__main__":
    main()
