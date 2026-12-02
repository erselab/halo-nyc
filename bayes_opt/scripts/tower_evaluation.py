#!/usr/bin/env python3
"""Evaluate HALO posterior emission maps against independent NYC tower CH4 (Jul-Aug 2023).

Towers (evaluation/observations): Commane group ASRC (56 m), LDEO (18 m), Rutgers (20 m)
(1-h means stamped at the END of the hour) and MNY Mineola (62 m), HCT Hamden (55 m),
SNJ Stockholm (53 m) (1-h, stamped at the START of the hour, flag 000 = good).
Footprints: evaluation/tower_footprints_2023JulAug.npz (build_tower_footprints.py);
file time taken as the start of the observed hour.

Background (Commane group, ACP paper): at each rural site (SNJ, HCT, LDEO) the upper
10th percentile of CH4 is excluded (here over the record available: 2023 for SNJ/HCT,
Jul-Aug 2023 for LDEO -- the paper used Jan 2023-Dec 2024); for each hour, 1000
bootstrap resamples with replacement per site over a centred 240-h window, requiring
>= 50% data availability; background = mean of all (3 x 1000) resample means;
uncertainty = their standard deviation.

Scenarios: posterior total CH4 flux density on the inversion's core grid for priors and
posteriors (reference runs as saved; M6 error model and M3T-matched prior uncertainty
re-solved from saved factors, §35-36). Modelled tower enhancement = footprint · flux
(nearest inversion cell to each 0.01° footprint cell).

Scored on well-mixed afternoon hours, 16-21 UTC (12-17 EDT), for all Jul-Aug days and
for the four HALO flight days.

Run from bayes_opt/:  python scripts/tower_evaluation.py
Outputs: figures/tower_evaluation/ (scores.csv, background.csv, hourly.csv, figures),
         evaluation/tower_scenarios.npz (flux maps, reused on re-runs)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
import m6_factor_followups as M  # noqa: E402

EVAL = "/scratch/scrowel3_lab/halo-nyc/evaluation"
OUT = "figures/tower_evaluation"
FP = f"{EVAL}/tower_footprints_2023JulAug.npz"
SCEN = f"{EVAL}/tower_scenarios.npz"
SITE_CODE = {"Stockholm": "SNJ", "Mineola": "MNY", "Hamden": "HCT", "ASRC": "ASRC", "LDEO": "LDEO",
             "Rutgers": "Rutgers"}
RURAL = ["SNJ", "HCT", "LDEO"]
URBAN = ["ASRC", "MNY", "Rutgers"]
FLIGHT_DAYS = ["2023-07-26", "2023-07-28", "2023-08-05", "2023-08-09"]
AFTERNOON_UTC = range(16, 22)


# ------------------------------------------------------------------ observations
def load_obs():
    import glob
    rows = []
    for p in sorted(glob.glob(f"{EVAL}/observations/*_1h_merge_*.txt")):
        site = os.path.basename(p).split("_")[0]
        d = pd.read_csv(p, comment="#")
        t = pd.to_datetime(d.UTC_time, utc=True) - pd.Timedelta(hours=1)        # end -> start of hour
        rows.append(pd.DataFrame(dict(site=site, time=t, ch4=pd.to_numeric(d.CH4_ppb, errors="coerce"))))
    for p in sorted(glob.glob(f"{EVAL}/observations/*-2023-ch4-*-1-hour-*.csv")):
        site = os.path.basename(p).split("-")[0]
        d = pd.read_csv(p, dtype={"ch4_flags": str})
        good = d.ch4_flags.astype(str).str.strip().isin(["000", "0"])
        t = pd.to_datetime(d.datetime_UTC.str.replace("Z", ""), utc=True)
        rows.append(pd.DataFrame(dict(site=site, time=t, ch4=d.ch4_ppb.where(good))))
    o = pd.concat(rows, ignore_index=True).dropna()
    return o.groupby(["site", "time"], as_index=False).ch4.mean()            # one value per site-hour


def background(obs, hours, n_boot=1000, window=240, seed=0):
    rng = np.random.default_rng(seed)
    half = window // 2
    per_site = {}
    for s in RURAL:
        d = obs[obs.site == s].set_index("time").ch4
        d = d[d <= d.quantile(0.9)]                                          # drop upper 10th percentile
        full = d.reindex(pd.date_range(hours.min() - pd.Timedelta(hours=half),
                                       hours.max() + pd.Timedelta(hours=half), freq="h", tz="UTC"))
        per_site[s] = full
    bg, sd, n_sites = [], [], []
    for t in hours:
        means = []
        for s, full in per_site.items():
            w = full.loc[t - pd.Timedelta(hours=half - 1): t + pd.Timedelta(hours=half)].dropna().values
            if w.size >= window * 0.5:
                means.append(rng.choice(w, size=(n_boot, w.size), replace=True).mean(axis=1))
        if means:
            allm = np.concatenate(means)
            bg.append(allm.mean()); sd.append(allm.std()); n_sites.append(len(means))
        else:
            bg.append(np.nan); sd.append(np.nan); n_sites.append(0)
    return pd.DataFrame(dict(time=hours, background=bg, background_sd=sd, n_sites=n_sites))


# ------------------------------------------------------------------ scenarios (flux maps)
def scenario_maps():
    if os.path.exists(SCEN):
        z = np.load(SCEN, allow_pickle=False)
        return {k: z[k] for k in z.files if k not in ("lat", "lon", "active")}, z["lat"], z["lon"], z["active"]
    meas, leg, b = M.m6_params()
    plan = [("M3T", M.CONTROL, [("M3T reference run", None), ("M3T + M6", 1.0), ("M3T + M6, α=4", 4.0),
                                ("M3T + M6, α=16", 16.0)]),
            ("EDGAR", "runs/inv_edgar_6flight", [("EDGAR reference run", None), ("EDGAR + M6", 1.0),
                                                 ("EDGAR + M6, matched core σ", 36.5),
                                                 ("EDGAR + M6, matched signal", 101.7)]),
            ("EPA", "runs/inv_epa_6flight", [("EPA reference run", None), ("EPA + M6", 1.0),
                                             ("EPA + M6, matched core σ", 31.7),
                                             ("EPA + M6, matched signal", 66.9)])]
    maps = {}
    for inv, path, cases in plan:
        S = FactorSolver(path)
        core, other = M.emission_split(S)
        ids, _ = S.view.legs(M.FLIGHT_DATA_DIR)
        key = (S.view.flight * 1000 + ids)[S.used]
        B = (key[:, None] == np.unique(key)[None, :]).astype(float)
        R6 = meas ** 2 * np.eye(S.n) + leg ** 2 * (B @ B.T) + b ** 2 * S.mdm_correlation(40.0)
        from scipy.linalg import cho_factor, cho_solve
        V, labels = [], []
        for lab, a in cases:
            if a is None:
                continue
            G = a * core + other + R6
            V.append(a * cho_solve(cho_factor(G, lower=True, check_finite=False), S.d, check_finite=False))
            labels.append(lab)
        V = np.column_stack(V)
        W = S.F["arrays"]["W"]
        xa = np.asarray(S.F["arrays"]["xa"]); mean_saved = np.asarray(S.F["arrays"]["mean"])
        X = np.zeros((xa.size, V.shape[1]))
        for r0 in range(0, xa.size, 4000):
            X[r0:r0 + 4000] = np.asarray(W[r0:r0 + 4000]) @ V
        X += xa[:, None]
        lay = S.F["layout"]; offs, s0 = {}, 0
        for blk in lay["blocks"]:
            offs[blk["name"]] = (s0, blk["size"]); s0 += blk["size"]

        def density(x):
            return sum(x[offs[c][0]:offs[c][0] + offs[c][1]] * S.view.group_prior[c] for c in lay["gridded_blocks"])
        maps[f"{inv} prior"] = density(xa)
        maps[f"{inv} reference run"] = density(mean_saved)
        for k, lab in enumerate(labels):
            maps[lab] = density(X[:, k])
        print(f"  maps for {inv}: " + ", ".join([f"{inv} prior", f"{inv} reference run"] + labels), flush=True)
        lat, lon, active = S.view.grid.lat, S.view.grid.lon, S.view.active
    np.savez(SCEN, lat=lat, lon=lon, active=active, **maps)
    return maps, lat, lon, active


def main():
    os.makedirs(OUT, exist_ok=True)
    fp = np.load(FP, allow_pickle=False)
    F = fp["F"]; site = np.array([SITE_CODE[s] for s in fp["site"]])
    t_fp = pd.to_datetime(pd.Series(fp["time_utc"]), format="%Y%m%d%H%M", utc=True).values
    maps, glat, glon, active = scenario_maps()

    # footprint 0.01° cells -> nearest inversion cell (active index, -1 if outside the core)
    flat_to_active = -np.ones(glat.size * glon.size, dtype=np.int64)
    flat_to_active[active] = np.arange(active.size)
    I = np.abs(glat[None, :] - fp["lat"][:, None]).argmin(1)
    J = np.abs(glon[None, :] - fp["lon"][:, None]).argmin(1)
    cell = flat_to_active[(I[:, None] * glon.size + J[None, :]).ravel()]
    inside = cell >= 0
    print(f"footprint cells inside the inversion core: {inside.mean():.1%}")
    mod = {}
    for k, dens in maps.items():
        d_fp = np.where(inside, dens[np.clip(cell, 0, None)], 0.0)
        mod[k] = (F @ d_fp.astype(np.float32)) * 1e3                       # ppm -> ppb

    obs = load_obs()
    hours = pd.date_range("2023-07-01", "2023-08-31 23:00", freq="h", tz="UTC")
    bg = background(obs, hours)
    bg.to_csv(f"{OUT}/background.csv", index=False)
    print(f"background: mean {bg.background.mean():.1f} ppb, bootstrap sd median {bg.background_sd.median():.1f} ppb, "
          f"hours with 3 sites {np.mean(bg.n_sites == 3):.0%}")

    df = pd.DataFrame(dict(site=site, time=pd.to_datetime(t_fp, utc=True), **mod))
    df = df.merge(obs, on=["site", "time"], how="left").merge(bg, on="time", how="left")
    df["obs_enh"] = df.ch4 - df.background
    df["hour"] = df.time.dt.hour
    df["date"] = df.time.dt.strftime("%Y-%m-%d")
    df.to_csv(f"{OUT}/hourly.csv", index=False)

    rows = []
    for subset, msk in (("all days", df.hour.isin(AFTERNOON_UTC)),
                        ("HALO flight days", df.hour.isin(AFTERNOON_UTC) & df.date.isin(FLIGHT_DAYS))):
        for s in URBAN + RURAL:
            d = df[msk & (df.site == s)].dropna(subset=["obs_enh"])
            for k in maps:
                m, o = d[k].values, d.obs_enh.values
                rows.append(dict(subset=subset, site=s, scenario=k, n=len(d), obs_mean=o.mean(), mod_mean=m.mean(),
                                 ratio_of_means=o.mean() / m.mean() if m.mean() else np.nan,
                                 slope_through_origin=(o @ m) / (m @ m) if (m @ m) else np.nan,
                                 r=np.corrcoef(o, m)[0, 1] if len(d) > 2 and m.std() > 0 else np.nan,
                                 bias=(m - o).mean(), rmse=np.sqrt(np.mean((m - o) ** 2))))
    sc = pd.DataFrame(rows)
    sc.to_csv(f"{OUT}/scores.csv", index=False)
    pd.set_option("display.width", 250)
    for subset in ("all days", "HALO flight days"):
        print(f"\n=== afternoon (16-21 UTC), {subset}: observed vs modelled mean enhancement (ppb), urban sites")
        t = sc[(sc.subset == subset) & sc.site.isin(URBAN)]
        print(t.pivot_table(index="scenario", columns="site", values="mod_mean", sort=False).round(1).to_string())
        print("observed:", t.groupby("site").obs_mean.first().round(1).to_dict(),
              "n:", t.groupby("site").n.first().to_dict())
        print("correlation r:")
        print(t.pivot_table(index="scenario", columns="site", values="r", sort=False).round(2).to_string())


if __name__ == "__main__":
    main()
