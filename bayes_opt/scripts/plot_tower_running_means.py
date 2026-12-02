#!/usr/bin/env python3
"""Rural-tower running-mean backgrounds per site vs the background HALO assumes.

(a) Each rural site's background (upper 10% of its record removed; 240-h centred running
    mean with >= 50% availability -- the Commane-group method per site), the combined
    backgrounds (SNJ+HCT and three-site, dropout-corrected; the original three-site
    bootstrap average), and HALO's assumed background per flight (reference run: fixed
    background + solved per-flight offset; flight mean with the 5-95% range over receptors).
(b) The same as anomalies from each series' Jul-Aug (or six-flight) mean, so day-to-day
    changes can be compared despite the column-vs-surface level difference.

Run from bayes_opt/:  python scripts/plot_tower_running_means.py
Output: figures/tower_evaluation/tower_running_means_vs_halo.png/.pdf
"""
import os
import sys

import numpy as np
import pandas as pd
import netCDF4
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402
from halo_oe.background import _resolve_flight_data_path  # noqa: E402
import tower_evaluation as TE  # noqa: E402
from tower_background_variants import site_backgrounds, corrected_mean  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
FDD = "/scratch/scrowel3_lab/halo-nyc/flight_data"
OUT = "figures/tower_evaluation"
SITE_COL = {"SNJ": "#00b894", "HCT": "#f2a600", "LDEO": "#6a4ce2"}
SITE_LAB = {"SNJ": "SNJ Stockholm (53 m)", "HCT": "HCT Hamden (55 m)", "LDEO": "LDEO (18 m, Commane)"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
HALO_COL = "#b52b2c"


def main():
    obs = TE.load_obs()
    hours = pd.date_range("2023-07-01", "2023-08-31 23:00", freq="h", tz="UTC")
    B = site_backgrounds(obs, hours)
    comb = {"SNJ + HCT (dropout-corrected)": corrected_mean(B, ["SNJ", "HCT"]),
            "three sites (dropout-corrected)": corrected_mean(B, ["SNJ", "HCT", "LDEO"]),
            "three sites, original average": TE.background(obs, hours).set_index("time").background}
    comb_style = {"SNJ + HCT (dropout-corrected)": dict(color=INK, lw=1.6, ls="-"),
                  "three sites (dropout-corrected)": dict(color=INK, lw=1.6, ls="--"),
                  "three sites, original average": dict(color=INK2, lw=1.0, ls=":")}

    v = BundleView(CONTROL); r = v.receptors
    with netCDF4.Dataset(f"{CONTROL}/fields.nc") as ds:
        bc = np.asarray(ds["bc"][:])
    hal = []
    for i, fid in enumerate(v.flight_ids):
        m = v.flight == i
        with h5py.File(_resolve_flight_data_path(fid, FDD), "r") as f:
            t_h = np.asarray(f["time"][:], float)
        day = pd.Timestamp(f"{fid[:4]}-{fid[4:6]}-{fid[6:8]}", tz="UTC")
        b = (r["receptor_background"][m] + bc[i]) * 1e3
        tm = day + pd.to_timedelta(np.median(t_h), unit="h")
        hal.append(dict(flight=fid, time=tm, mean=b.mean(), p5=np.percentile(b, 5), p95=np.percentile(b, 95)))
    hal = pd.DataFrame(hal)

    fig, (a, b) = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, constrained_layout=True,
                               gridspec_kw=dict(height_ratios=[1.6, 1]))
    for s in TE.RURAL:
        a.plot(B.index, B[s], color=SITE_COL[s], lw=2, label=f"{SITE_LAB[s]}: 240-h running mean")
    for k, sty in comb_style.items():
        a.plot(comb[k].index, comb[k].values, label=k, **sty)
    a.errorbar(hal.time, hal["mean"], yerr=[hal["mean"] - hal.p5, hal.p95 - hal["mean"]], fmt="D", color=HALO_COL,
               ms=7, capsize=3, lw=1.4, label="HALO assumed background (column): flight mean, 5–95% of receptors")
    for _, rr in hal.iterrows():
        a.annotate(rr.flight[4:], (rr.time, rr.p5), xytext=(0, -12), textcoords="offset points", ha="center",
                   fontsize=7, color=HALO_COL)
    a.set_ylabel("CH₄ (ppb)")
    a.set_title("Rural-tower backgrounds per site (upper 10% removed, 240-h centred mean) and the background "
                "HALO assumes (column XCH₄; ~20% of its weight lies below 1.5 km)", fontsize=9, loc="left")
    a.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper left")
    a.set_ylim(1880, 2085)

    for s in TE.RURAL:
        x = B[s] - B[s].mean()
        b.plot(B.index, x, color=SITE_COL[s], lw=1.8, label=SITE_LAB[s])
    for k in ("SNJ + HCT (dropout-corrected)", "three sites (dropout-corrected)"):
        x = comb[k] - comb[k].mean()
        b.plot(x.index, x.values, **comb_style[k], label=k)
    b.plot(hal.time, hal["mean"] - hal["mean"].mean(), "D", color=HALO_COL, ms=7,
           label="HALO background, anomaly from the six-flight mean")
    b.axhline(0, color=INK2, lw=0.8)
    b.set_ylabel("anomaly (ppb)")
    b.set_title("Anomalies from each series' mean: the 240-h running means vary by ±10–15 ppb; "
                "HALO's flight-to-flight background varies by ±20 ppb", fontsize=9, loc="left")
    b.legend(fontsize=7.5, frameon=False, ncol=3, loc="lower left")
    for ax in (a, b):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID, lw=0.5); ax.tick_params(labelsize=8)
        for d in TE.FLIGHT_DAYS:
            ax.axvspan(pd.Timestamp(d, tz="UTC"), pd.Timestamp(d, tz="UTC") + pd.Timedelta(days=1),
                       color=HALO_COL, alpha=0.06, lw=0)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/tower_running_means_vs_halo.{ext}", dpi=150)
    print("site background means:", B.mean().round(1).to_dict(), "| HALO flight means:",
          dict(zip(hal.flight, hal["mean"].round(1))))
    print(f"wrote {OUT}/tower_running_means_vs_halo.png/.pdf")


if __name__ == "__main__":
    main()
