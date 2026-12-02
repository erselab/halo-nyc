#!/usr/bin/env python3
"""Compare the tower-derived CH4 background with the background the HALO inversion assumes.

Tower background: the Commane-group three-site (SNJ, HCT, LDEO) bootstrap estimate
(tower_evaluation.background), plus the raw rural-site hourly values.
HALO background (reference run, runs/inv_m3t_6flight): per receptor, the fixed background
(lower-envelope plane + pre-fitted leg offsets, fields.nc receptor_background) plus the
solved per-flight offset (fields.nc bc). HALO XCH4 is a lidar column average weighted by
`wf` on height `z` (flight files), the towers are near-surface, so absolute levels differ in
meaning; compared are (1) flight-to-flight changes, (2) drift during each flight, (3)
spatial gradients, and (4) the column weighting, to judge how a surface change maps
into the column.

Run from bayes_opt/:  python scripts/tower_background_vs_halo.py
Outputs: figures/tower_evaluation/background_vs_halo.csv, background_vs_halo.png
"""
import os
import sys

import numpy as np
import pandas as pd
import h5py
import netCDF4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402
from halo_oe.background import _resolve_flight_data_path  # noqa: E402
import tower_evaluation as TE  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
FDD = "/scratch/scrowel3_lab/halo-nyc/flight_data"
OUT = "figures/tower_evaluation"
RURAL_XY = {"SNJ": (41.143556, -74.538718), "HCT": (41.433705, -72.945224), "LDEO": (41.00218, -73.90966)}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def plane_gradient(lat, lon, val):
    """Least-squares plane val = a + gx*x + gy*y (x, y km); returns gradient (ppb/100 km) and bearing."""
    lat0, lon0 = np.mean(lat), np.mean(lon)
    x = (np.asarray(lon) - lon0) * 111.32 * np.cos(np.radians(lat0)); y = (np.asarray(lat) - lat0) * 110.57
    A = np.c_[np.ones_like(x), x, y]
    c = np.linalg.lstsq(A, np.asarray(val), rcond=None)[0]
    g = np.hypot(c[1], c[2]) * 100
    bearing = (np.degrees(np.arctan2(c[1], c[2])) + 360) % 360            # direction of increase
    return g, bearing, c[1] * 100, c[2] * 100


def main():
    os.makedirs(OUT, exist_ok=True)
    v = BundleView(CONTROL)
    r = v.receptors
    with netCDF4.Dataset(f"{CONTROL}/fields.nc") as ds:
        bc = np.asarray(ds["bc"][:])
    obs = TE.load_obs()
    hours = pd.date_range("2023-07-15", "2023-08-20 23:00", freq="h", tz="UTC")
    bg = TE.background(obs, hours).set_index("time")
    rural = {s: obs[obs.site == s].set_index("time").ch4 for s in RURAL_XY}

    rows, wf_rows = [], []
    for i, fid in enumerate(v.flight_ids):
        m = v.flight == i
        with h5py.File(_resolve_flight_data_path(fid, FDD), "r") as f:
            t_h = np.asarray(f["time"][:], float)
            wf = np.asarray(f["wf"][:], float); z = np.asarray(f["z"][:], float)
            alt = np.asarray(f["flight_alt"][:], float)
        day = pd.Timestamp(f"{fid[:4]}-{fid[4:6]}-{fid[6:8]}", tz="UTC")
        t = day + pd.to_timedelta(t_h, unit="h")
        lat, lon = r["receptor_lat"][m], r["receptor_lon"][m]
        fixed = r["receptor_background"][m] * 1e3                         # ppm -> ppb
        legoff = r["receptor_background_offset"][m] * 1e3
        halo_bg = fixed + bc[i] * 1e3
        # tower background interpolated to each receptor time
        bgs = bg.background.reindex(bg.index.union(pd.DatetimeIndex(t))).interpolate("time").loc[t].values
        bsd = bg.background_sd.reindex(bg.index.union(pd.DatetimeIndex(t))).interpolate("time").loc[t].values
        th = (t - t[0]).total_seconds().values / 3600
        win = (bg.index >= t.min().floor("h")) & (bg.index <= t.max().ceil("h"))
        rur = {s: x[(x.index >= t.min().floor("h")) & (x.index <= t.max().ceil("h"))].mean() for s, x in rural.items()}
        g_t, b_t, gx_t, gy_t = plane_gradient([RURAL_XY[s][0] for s in rur], [RURAL_XY[s][1] for s in rur],
                                              [rur[s] for s in rur])
        g_h, b_h, gx_h, gy_h = plane_gradient(lat, lon, fixed - legoff)
        # column weighting: fraction of the weighting function within the lowest 1, 1.5, 2 km
        if wf.ndim == 2 and wf.shape[-1] == z.shape[-1]:
            wsum = np.nansum(wf, axis=-1)
            frac = {k: np.nanmean(np.nansum(np.where(z <= k, wf, 0), axis=-1) / wsum) for k in (1000, 1500, 2000)}
        else:
            frac = {k: np.nan for k in (1000, 1500, 2000)}
        rows.append(dict(flight=fid, start_utc=t.min().strftime("%H:%M"), end_utc=t.max().strftime("%H:%M"),
                         halo_bg_mean_ppb=halo_bg.mean(), halo_bg_fixed_ppb=fixed.mean(), halo_flight_offset_ppb=bc[i] * 1e3,
                         halo_leg_offset_range_ppb=legoff.max() - legoff.min(),
                         halo_bg_drift_ppb_per_h=np.polyfit(th, halo_bg, 1)[0],
                         tower_bg_mean_ppb=np.nanmean(bgs), tower_bg_sd_ppb=np.nanmean(bsd),
                         tower_bg_drift_ppb_per_h=np.polyfit(th, bgs, 1)[0] if np.isfinite(bgs).all() else np.nan,
                         **{f"rural_{s}_ppb": rur[s] for s in rur},
                         tower_grad_ppb_per_100km=g_t, tower_grad_bearing=b_t,
                         halo_plane_grad_ppb_per_100km=g_h, halo_plane_grad_bearing=b_h,
                         mean_flight_alt_m=np.nanmean(alt),
                         **{f"wf_frac_below_{k}m": frac[k] for k in frac}))
        if fid == v.flight_ids[0]:
            print(f"flight file wf shape {wf.shape}, z shape {z.shape}, z range {np.nanmin(z):.0f}-{np.nanmax(z):.0f}")
    t = pd.DataFrame(rows)
    t["halo_minus_tower_ppb"] = t.halo_bg_mean_ppb - t.tower_bg_mean_ppb
    for c in ("halo_bg_mean_ppb", "tower_bg_mean_ppb"):
        t[c.replace("_mean_ppb", "_anomaly_ppb")] = t[c] - t[c].mean()
    t.to_csv(f"{OUT}/background_vs_halo.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["flight", "start_utc", "end_utc", "halo_bg_mean_ppb", "halo_flight_offset_ppb", "tower_bg_mean_ppb",
             "tower_bg_sd_ppb", "halo_minus_tower_ppb", "halo_bg_anomaly_ppb", "tower_bg_anomaly_ppb"]]
          .round(1).to_string(index=False))
    print(f"\nflight-to-flight correlation of anomalies: r = {np.corrcoef(t.halo_bg_anomaly_ppb, t.tower_bg_anomaly_ppb)[0, 1]:.2f}; "
          f"HALO − tower: mean {t.halo_minus_tower_ppb.mean():.1f}, sd {t.halo_minus_tower_ppb.std():.1f} ppb")
    print(t[["flight", "halo_bg_drift_ppb_per_h", "tower_bg_drift_ppb_per_h", "halo_leg_offset_range_ppb",
             "halo_plane_grad_ppb_per_100km", "halo_plane_grad_bearing", "tower_grad_ppb_per_100km", "tower_grad_bearing",
             "rural_SNJ_ppb", "rural_HCT_ppb", "rural_LDEO_ppb"]].round(1).to_string(index=False))
    print(t[["flight", "mean_flight_alt_m", "wf_frac_below_1000m", "wf_frac_below_1500m", "wf_frac_below_2000m"]]
          .round(2).to_string(index=False))

    # figure
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    ax = axs[0]
    ax.fill_between(bg.index, bg.background - bg.background_sd, bg.background + bg.background_sd,
                    color="#84b9f3", alpha=0.4, lw=0, label="tower background ±1σ (bootstrap)")
    ax.plot(bg.index, bg.background, color="#1757ac", lw=1.2)
    for s, c in zip(RURAL_XY, ["#00b894", "#f2a600", "#6a4ce2"]):
        x = rural[s]; x = x[(x.index >= hours[0]) & (x.index <= hours[-1])]
        ax.plot(x.index, x.values, lw=0.5, color=c, alpha=0.6, label=f"{s} hourly")
    for _, rr in t.iterrows():
        tm = pd.Timestamp(f"{rr.flight[:4]}-{rr.flight[4:6]}-{rr.flight[6:8]}", tz="UTC") + pd.Timedelta(hours=16)
        ax.plot(tm, rr.halo_bg_mean_ppb, "D", color="#b52b2c", ms=6)
    ax.plot([], [], "D", color="#b52b2c", label="HALO background, flight mean (column)")
    ax.set_ylim(1900, 2150); ax.set_ylabel("CH₄ (ppb)")
    ax.set_title("Tower background (SNJ/HCT/LDEO bootstrap) and HALO's assumed background", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper left")
    ax = axs[1]
    ax.plot(t.tower_bg_anomaly_ppb, t.halo_bg_anomaly_ppb, "o", color="#257de0", ms=7)
    for _, rr in t.iterrows():
        ax.annotate(rr.flight[4:], (rr.tower_bg_anomaly_ppb, rr.halo_bg_anomaly_ppb), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    lim = max(np.abs(t[["tower_bg_anomaly_ppb", "halo_bg_anomaly_ppb"]].values).max() * 1.2, 5)
    ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.8, ls="--")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("tower background anomaly (ppb)"); ax.set_ylabel("HALO background anomaly (ppb)")
    ax.set_title("Flight-to-flight changes (anomaly from 6-flight mean)", fontsize=9, loc="left")
    ax = axs[2]
    y = np.arange(len(t))[::-1]
    ax.barh(y + 0.2, t.halo_bg_drift_ppb_per_h, height=0.38, color="#b52b2c", label="HALO background")
    ax.barh(y - 0.2, t.tower_bg_drift_ppb_per_h, height=0.38, color="#1757ac", label="tower background")
    ax.set_yticks(y); ax.set_yticklabels(t.flight); ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("drift during flight (ppb/h)"); ax.legend(fontsize=7, frameon=False)
    ax.set_title("Background drift within each flight", fontsize=9, loc="left")
    for a in axs:
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        a.tick_params(labelsize=8); a.grid(color=GRID, lw=0.5)
    fig.savefig(f"{OUT}/background_vs_halo.png", dpi=140)
    print(f"wrote {OUT}/background_vs_halo.csv, background_vs_halo.png")


if __name__ == "__main__":
    main()
