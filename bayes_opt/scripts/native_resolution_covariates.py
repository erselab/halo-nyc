#!/usr/bin/env python3
"""Native-resolution (2 Hz) HALO XCH4 inside each 1 km receptor, and its covariates.

The 1 km receptors (flight_data/*_full_1000m.h5) were made by
flight_data/coarsen_track_files.py from the full products (*_full.h5): a trailing
rolling mean over dx/220 s, then groups of consecutive samples within dx of each group's
first sample (geodesic). This replicates that grouping literally -- including its
indexing quirk (the group's first sample is counted twice, and the sample after each
group is skipped) -- so every 2 Hz sample is assigned to its 1 km receptor; it checks the
replicated receptors against the 1 km file.

Then, per receptor, the raw 2 Hz XCH4_clear spread, and the within-receptor regression of
(XCH4 − receptor mean) on the within-receptor deviations of native covariates:
SSE_clear (lidar scattering-surface elevation), DEM_altitude and laser_ground_spot_DEM
(GLOBE), SSE − spot DEM, IWF_clear, gps_alt, MixedLayerHeight, elapsed time. Within-receptor
deviations remove everything at >= 1 km scale (emissions, background, transport, smooth
instrument drift), isolating native-resolution effects. Across receptors, the
receptor-mean covariates are related to the inversion's posterior residual (control).

Run from bayes_opt/:  python scripts/native_resolution_covariates.py [flight ids...]
Outputs: figures/native_resolution/{within_bin_stats,within_regression,across_bin}.csv,
         receptor_covariates_<flight>.csv (1 km receptor-mean covariates), figures
"""
import os
import sys

import numpy as np
import pandas as pd
import h5py
import datetime as dt
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402

FDD = "/scratch/scrowel3_lab/halo-nyc/flight_data"
OUT = "figures/native_resolution"
CONTROL = "runs/inv_m3t_6flight"
DX = 1000.0
FLIGHTS = ["20230726_1", "20230726_2", "20230728_1", "20230728_2", "20230805", "20230809"]
T_LIMS = [[13.55, 16.11], [18.2, 20.75], [13.55, 16.07], [18.2, 20.75], [13.7, 16.85], [16.98, 20.15]]
COV = {"SSE": "CH4DataProducts/SSE_clear", "DEM": "UserInput/DEM_altitude",
       "spotDEM": "UserInput/laser_ground_spot_DEM", "IWF": "CH4DataProducts/IWF_clear",
       "alt": "Nav_Data/gps_alt", "MLH": "CH4DataProducts/MixedLayerHeight"}


def fname(fid, suffix):
    d, *n = fid.split("_")
    return f"{FDD}/staqs-HALO-XCH4_LARC-G3_{d}_R1_F{n[0] if n else 1}_{suffix}.h5"


def geodesic_m(lat0, lon0, lat, lon):
    try:
        from geopy.distance import geodesic
        return np.array([geodesic((lat0, lon0), (a, b)).m for a, b in zip(lat, lon)])
    except ImportError:                                        # WGS84-free fallback (haversine)
        R = 6371008.8
        p = np.radians
        a = np.sin(p(lat - lat0) / 2) ** 2 + np.cos(p(lat0)) * np.cos(p(lat)) * np.sin(p(lon - lon0) / 2) ** 2
        return 2 * R * np.arcsin(np.sqrt(a))


def assign_members(f, fid):
    """Assign each valid 2 Hz sample to its 1 km receptor: the receptor nearest in time
    (receptor time = mean of its members), if within DX in distance and within the
    flight's time window. Returns per-receptor member indices into the raw arrays, the
    1 km file's receptor table, and a check: receptor xch4 vs the mean of its members."""
    x = np.asarray(f["CH4DataProducts/XCH4_clear"][:]).ravel()
    t = np.asarray(f["Nav_Data/gps_time"][:]).ravel()
    lat = np.asarray(f["Nav_Data/gps_lat"][:]).ravel(); lon = np.asarray(f["Nav_Data/gps_lon"][:]).ravel()
    with h5py.File(fname(fid, "full_1000m"), "r") as g:
        ref = np.c_[g["lat"][:], g["lon"][:], g["time"][:], g["xch4"][:]]
    ifl = FLIGHTS.index(fid)
    ok = np.isfinite(x) & (t > T_LIMS[ifl][0]) & (t < T_LIMS[ifl][1])
    idx = np.flatnonzero(ok)
    rt = ref[:, 2]
    o = np.argsort(rt)
    pos = np.clip(np.searchsorted(rt[o], t[idx]), 1, len(rt) - 1)
    cand = np.c_[o[pos - 1], o[pos]]
    best = np.where(np.abs(rt[cand[:, 0]] - t[idx]) <= np.abs(rt[cand[:, 1]] - t[idx]), cand[:, 0], cand[:, 1])
    R = 6371008.8; p = np.radians
    a = np.sin(p(lat[idx] - ref[best, 0]) / 2) ** 2 + np.cos(p(ref[best, 0])) * np.cos(p(lat[idx])) * \
        np.sin(p(lon[idx] - ref[best, 1]) / 2) ** 2
    dist = 2 * R * np.arcsin(np.sqrt(a))
    keep = dist < DX
    groups = [idx[keep][best[keep] == r] for r in range(len(ref))]
    mean_members = np.array([np.nanmean(x[g]) if len(g) else np.nan for g in groups])
    return groups, ref, mean_members, float(np.mean(~keep))


def main():
    fids = sys.argv[1:] or [f for f in FLIGHTS if os.path.exists(fname(f, "full"))]
    os.makedirs(OUT, exist_ok=True)
    view = BundleView(CONTROL)
    rows_stat, rows_reg, rows_x = [], [], []
    for fid in fids:
        ifl = FLIGHTS.index(fid)
        f = h5py.File(fname(fid, "full"), "r")
        groups, ref, mmean, frac_far = assign_members(f, fid)
        rep = ref
        dd = (mmean - ref[:, 3]) * 1e3
        print(f"{fid}: {len(ref)} receptors; valid 2 Hz samples assigned {sum(len(g) for g in groups)} "
              f"({frac_far:.1%} > 1 km from nearest-in-time receptor, dropped); receptor xch4 − mean of its "
              f"members: median |diff| {np.nanmedian(np.abs(dd)):.2f} ppb, r {np.corrcoef(mmean[np.isfinite(mmean)], ref[np.isfinite(mmean), 3])[0, 1]:.4f}, "
              f"receptors with no member {np.mean([len(g) == 0 for g in groups]):.1%}", flush=True)
        raw = {"xch4": np.asarray(f["CH4DataProducts/XCH4_clear"][:]).ravel(),
               "x2hz": np.asarray(f["CH4DataProducts/XCH4_clear_2hz"][:]).ravel(),
               "t": np.asarray(f["Nav_Data/gps_time"][:]).ravel()}
        for k, p in COV.items():
            v = np.asarray(f[p][:]).ravel().astype(float); v[v < -9000] = np.nan
            raw[k] = v
        raw["SSE_minus_spotDEM"] = raw["SSE"] - raw["spotDEM"]
        raw["SSE_minus_DEM"] = raw["SSE"] - raw["DEM"]
        f.close()
        # per-receptor stats and within-receptor deviations
        cov_names = ["SSE", "DEM", "spotDEM", "SSE_minus_spotDEM", "SSE_minus_DEM", "IWF", "alt", "MLH", "t"]
        dev = {k: [] for k in ["xch4"] + cov_names}
        rec = []
        for r, g in enumerate(groups):
            x = raw["xch4"][g]; ok = np.isfinite(x)
            row = dict(flight=fid, receptor=r, n_raw=len(g), n_valid=int(ok.sum()),
                       xch4_sd_ppb=np.nanstd(x) * 1e3 if ok.sum() > 1 else np.nan,
                       xch4_range_ppb=(np.nanmax(x) - np.nanmin(x)) * 1e3 if ok.sum() > 1 else np.nan,
                       x2hz_sd_ppb=np.nanstd(raw["x2hz"][g]) * 1e3 if np.isfinite(raw["x2hz"][g]).sum() > 1 else np.nan)
            for k in cov_names:
                row[f"mean_{k}"] = np.nanmean(raw[k][g]) if np.isfinite(raw[k][g]).any() else np.nan
                row[f"sd_{k}"] = np.nanstd(raw[k][g]) if np.isfinite(raw[k][g]).sum() > 1 else np.nan
            rec.append(row)
            if ok.sum() >= 3:
                for k in ["xch4"] + cov_names:
                    v = raw[k][g][ok]
                    dev[k].append(v - np.nanmean(v))
        rec = pd.DataFrame(rec)
        rec.to_csv(f"{OUT}/receptor_covariates_{fid}.csv", index=False)
        D = pd.DataFrame({k: np.concatenate(v) for k, v in dev.items()})
        for k in cov_names:
            m = D[["xch4", k]].dropna()
            if len(m) > 50 and m[k].std() > 0:
                b = np.polyfit(m[k], m.xch4 * 1e3, 1)[0]
                rows_reg.append(dict(flight=fid, covariate=k, n=len(m), slope_ppb_per_unit=b,
                                     r=np.corrcoef(m[k], m.xch4)[0, 1], cov_within_sd=m[k].std()))
        # multiple regression within receptors
        mm = D[["xch4", "SSE_minus_spotDEM", "IWF", "alt", "t"]].dropna()
        if len(mm) > 50:
            Xd = np.c_[mm[["SSE_minus_spotDEM", "IWF", "alt", "t"]].values]
            Xd = (Xd - Xd.mean(0)) / np.where(Xd.std(0) > 0, Xd.std(0), 1)
            beta, *_ = np.linalg.lstsq(Xd, mm.xch4.values * 1e3, rcond=None)
            r2 = 1 - np.var(mm.xch4.values * 1e3 - Xd @ beta) / np.var(mm.xch4.values * 1e3)
            rows_reg.append(dict(flight=fid, covariate="multiple: SSE−spotDEM, IWF, alt, t (std. coefs, ppb/σ)",
                                 n=len(mm), slope_ppb_per_unit=np.nan, r=np.sqrt(max(r2, 0)),
                                 cov_within_sd=np.nan, coefs=" ".join(f"{c:+.2f}" for c in beta)))
        # across receptors vs posterior residual of the control (if receptor counts align)
        fm = view.flight_mask(fid)
        res = view.resid[fm]
        if len(res) == len(rec):
            for k in cov_names + ["xch4_sd_ppb", "n_valid"]:
                col = f"mean_{k}" if k in cov_names else k
                m = pd.DataFrame(dict(a=rec[col], r=res)).dropna()
                if len(m) > 20 and m.a.std() > 0:
                    rows_x.append(dict(flight=fid, receptor_covariate=col, n=len(m),
                                       r_with_posterior_residual=np.corrcoef(m.a, m.r)[0, 1],
                                       slope_ppb_per_unit=np.polyfit(m.a, m.r * 1e3, 1)[0]))
        else:
            print(f"  {fid}: bundle has {len(res)} receptors vs {len(rec)} replicated; skipping across-receptor step")
        rows_stat.append(dict(flight=fid, receptors=len(rec), raw_in_window=int(sum(len(g) for g in groups)),
                              median_n_valid=rec.n_valid.median(), frac_receptors_lt5_valid=np.mean(rec.n_valid < 5),
                              median_within_sd_ppb=rec.xch4_sd_ppb.median(),
                              median_within_sd_2hz_ppb=rec.x2hz_sd_ppb.median(),
                              between_receptor_sd_ppb=np.nanstd(rep[:, 3]) * 1e3,
                              median_sd_SSE_m=rec.sd_SSE.median(), median_sd_SSEmspotDEM_m=rec.sd_SSE_minus_spotDEM.median(),
                              median_abs_mean_SSEmspotDEM_m=rec.mean_SSE_minus_spotDEM.abs().median()))
        # figure per flight
        fig, axs = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
        axs[0].hist(rec.xch4_sd_ppb.dropna(), bins=50, color="#257de0")
        axs[0].set_xlabel("within-receptor SD of 2 Hz XCH₄ (ppb)"); axs[0].set_title(f"{fid}: spread inside 1 km receptors", loc="left", fontsize=9)
        for ax, k, lab in ((axs[1], "SSE_minus_spotDEM", "SSE − laser-spot DEM (m), within-receptor deviation"),
                           (axs[2], "IWF", "IWF, within-receptor deviation")):
            m = D[["xch4", k]].dropna()
            if len(m) > 50:
                q = pd.qcut(m[k], 20, duplicates="drop")
                g = m.groupby(q, observed=True).agg(x=(k, "mean"), y=("xch4", "mean"), s=("xch4", "sem"))
                ax.errorbar(g.x, g.y * 1e3, yerr=g.s * 1e3, fmt="o", color="#191919", ms=4)
                ax.axhline(0, color="#666666", lw=0.6)
            ax.set_xlabel(lab); ax.set_ylabel("XCH₄ deviation (ppb)")
            ax.set_title("binned means (20 quantiles) ±1 s.e.", loc="left", fontsize=9)
        fig.savefig(f"{OUT}/within_bins_{fid}.png", dpi=130); plt.close(fig)

    st = pd.DataFrame(rows_stat); rg = pd.DataFrame(rows_reg); ax_ = pd.DataFrame(rows_x)
    st.to_csv(f"{OUT}/within_bin_stats.csv", index=False)
    rg.to_csv(f"{OUT}/within_regression.csv", index=False)
    ax_.to_csv(f"{OUT}/across_bin.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== within-receptor spread"); print(st.round(2).to_string(index=False))
    print("\n=== within-receptor regression of XCH4 deviation (ppb) on covariate deviation")
    print(rg.round(4).to_string(index=False))
    if len(ax_):
        print("\n=== receptor-mean covariates vs control posterior residual")
        print(ax_.pivot_table(index="receptor_covariate", columns="flight", values="r_with_posterior_residual")
              .round(2).to_string())


if __name__ == "__main__":
    main()
