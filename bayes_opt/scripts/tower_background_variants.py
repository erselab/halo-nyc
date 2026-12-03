#!/usr/bin/env python3
"""Tower scores under alternative backgrounds (network-consistency check).

The three rural sites disagree persistently: LDEO (Commane group) is 30-48 ppb below
SNJ and HCT (the other network's files), and SNJ is missing ~43% of hours, so the
plain three-site average jumps when a site drops out. MNY's file has the SNJ/HCT
network's format, but the tower is also listed as a Commane site, so its calibration
chain is uncertain. Backgrounds compared (each site: upper 10% removed, 240-h centred
mean with >= 50% availability -- the deterministic equivalent of the bootstrap mean):

  snj_hct      SNJ + HCT, dropout-corrected (other network)
  ldeo         LDEO only (Commane network)
  three_corr   SNJ + HCT + LDEO, dropout-corrected (each site's mean offset from the
               three-site mean removed before averaging; level = mean of the sites)
  three_orig   the original three-site average (tower_evaluation.py, bootstrap)

Reuses figures/tower_evaluation/hourly.csv (modelled enhancements per scenario).
Run from bayes_opt/:  python scripts/tower_background_variants.py
Output: figures/tower_evaluation/scores_background_variants.csv
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import tower_evaluation as TE  # noqa: E402

OUT = "figures/tower_evaluation"


def site_backgrounds(obs, hours):
    out = {}
    for s in TE.RURAL:
        d = obs[obs.site == s].set_index("time").ch4
        d = d[d <= d.quantile(0.9)]
        full = d.reindex(pd.date_range(hours[0] - pd.Timedelta(hours=120), hours[-1] + pd.Timedelta(hours=120),
                                       freq="h", tz="UTC"))
        out[s] = full.rolling(240, center=True, min_periods=120).mean().reindex(hours)
    return pd.DataFrame(out)


def corrected_mean(B, sites):
    """Dropout-robust average: remove each site's mean offset (over hours where all are
    present) before averaging, then restore the overall level."""
    sub = B[sites]
    both = sub.dropna()
    off = (both.sub(both.mean(axis=1), axis=0)).mean()           # each site's offset from the site mean
    return sub.sub(off, axis=1).mean(axis=1)                      # NaN-skipping mean of offset-free sites


def main():
    hourly = pd.read_csv(f"{OUT}/hourly.csv", parse_dates=["time"])
    hourly["time"] = pd.to_datetime(hourly.time, utc=True)
    scen = [c for c in hourly.columns if c.split()[0].rstrip(",") in ("M3T", "EDGAR", "EPA")]
    obs = TE.load_obs()
    hours = pd.date_range("2023-07-01", "2023-08-31 23:00", freq="h", tz="UTC")
    B = site_backgrounds(obs, hours)
    bgs = pd.DataFrame(dict(snj_hct=corrected_mean(B, ["SNJ", "HCT"]), ldeo=B["LDEO"],
                            three_corr=corrected_mean(B, ["SNJ", "HCT", "LDEO"])), index=hours)
    bgs.index.name = "time"
    print("background levels (Jul-Aug mean, ppb):", bgs.mean().round(1).to_dict(),
          "| original three-site:", round(hourly.groupby("time").background.first().mean(), 1))
    print("coverage (fraction of hours with a value):", bgs.notna().mean().round(2).to_dict())
    h = hourly.merge(bgs.reset_index(), on="time", how="left")
    h["three_orig"] = h.background
    rows = []
    for subset, sel in (("all days", h.hour.isin(TE.AFTERNOON_UTC)),
                        ("HALO flight days", h.hour.isin(TE.AFTERNOON_UTC) & h.date.isin(TE.FLIGHT_DAYS))):
        for s in TE.URBAN:
            for bname in ("snj_hct", "ldeo", "three_corr", "three_orig"):
                d = h[sel & (h.site == s)].dropna(subset=["ch4", bname])
                o = (d.ch4 - d[bname]).values
                for k in scen:
                    m = d[k].values
                    rows.append(dict(subset=subset, site=s, background=bname, scenario=k, n=len(d),
                                     obs_mean=o.mean(), mod_mean=m.mean(),
                                     r=np.corrcoef(o, m)[0, 1] if len(d) > 2 and m.std() > 0 else np.nan,
                                     bias=(m - o).mean()))
    sc = pd.DataFrame(rows)
    sc.to_csv(f"{OUT}/scores_background_variants.csv", index=False)
    pd.set_option("display.width", 250)
    pick = ["M3T prior", "M3T reference run", "M3T + M6", "M3T + M6, α=4", "M3T + M6, α=16", "EDGAR + M6",
            "EDGAR + M6, matched core σ", "EPA + M6", "EPA + M6, matched core σ"]
    for subset in ("all days", "HALO flight days"):
        t = sc[sc.subset == subset]
        print(f"\n=== {subset}, afternoon 16-21 UTC: observed mean enhancement (ppb) by background, n")
        print(t.groupby(["site", "background"])[["obs_mean", "n"]].first().round(1).unstack("background").to_string())
        print("modelled mean enhancement (ppb), same hours as the snj_hct / ldeo rows:")
        print(t[t.background.isin(["snj_hct", "ldeo"]) & t.scenario.isin(pick)]
              .pivot_table(index="scenario", columns=["site", "background"], values="mod_mean", sort=False)
              .loc[pick].round(1).to_string())
        print("correlation r (ldeo / snj_hct):")
        print(t[t.background.isin(["snj_hct", "ldeo"]) & t.scenario.isin(pick)]
              .pivot_table(index="scenario", columns=["site", "background"], values="r", sort=False)
              .loc[pick].round(2).to_string())


if __name__ == "__main__":
    main()
