#!/usr/bin/env python3
"""Find plume-like residual blobs and the point sources that could explain them (§35).

1. Blobs: per flight, in track order, the control's posterior residual minus a
   running median (15 receptors) -- a high-pass that keeps sharp excursions
   and drops leg-scale structure. Receptors beyond K robust σ (1.4826 MAD per
   flight) are flagged and grouped into runs on the same leg (gaps <= 2);
   >= 3 receptors = "plume", else "spike".
2. Candidates: named facilities (GHGRP landfills / wastewater / combustion with
   reported t CH4/yr; LMOP, CWNS, DMR, HIFLD natural gas by location) and the
   inventory's own point-like hot cells (local maxima in the top 0.5% of each
   category's prior density on the core grid).
3. Per blob, the mean STILT footprint of its receptors (read from the Jacobian
   files) and, for each candidate within 150 km:
     * nominal sensitivity and expected contribution (ppm; exact for prior
       cells, from the reported emission for GHGRP facilities);
     * IN KERNEL if its cell is inside the cells holding 90% of the footprint;
     * NEAR KERNEL if it is not, but would be after rotating the footprint
       about the blob by up to ±30° and/or stretching it ±25% (plausible HRRR
       wind direction / speed errors), or lies within 5 km of the kernel;
       the rotation/stretch needed and the resulting contribution are given;
     * NEARBY if neither, but within 10 km of the blob's track.
   Plus a displacement check: the along-track lag (km) maximising the
   correlation between observed and prior-modelled high-passed enhancement in
   a ±25-receptor window, and their peak ratio.

Run from bayes_opt/:  python scripts/plume_source_attribution.py [--k 4]
Outputs (figures/plume_sources/): blobs.csv, candidates.csv (top 20 per blob and class),
  blobs_<flight>.png, top_blobs.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import netCDF4
from scipy.ndimage import median_filter, maximum_filter, map_coordinates
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402
from halo_oe.flux import cell_areas_m2  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
JAC_DIR = "/scratch/scrowel3_lab/halo-nyc/stilt/harvard_jacobians"
FLIGHT_DATA_DIR = "/scratch/scrowel3_lab/halo-nyc/flight_data"
M3T_DATA = "/scratch/scrowel3_lab/M3T/python/src/m3t/data"
GHGRP_FAC = "/scratch/scrowel3_lab/M3T_Processed/M3T_Processed/GHGRP/facility_data.csv"
DMR = "/scratch/scrowel3_lab/M3T_Processed/M3T_Processed/DMR_data.csv"
OUT = "figures/plume_sources"
DOMAIN = (39.0, 43.0, -77.5, -70.0)
T_TO_UMOL_S = 1e12 / 16.04 / 3.15576e7          # t CH4/yr -> µmol/s
ROT = np.arange(-30, 31, 5); STRETCH = (0.75, 1.0, 1.25)
MAX_REC_PER_BLOB = 12
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b52b2c"])
SECTOR_STYLE = {"landfill": ("#f47230", "s"), "wastewater": ("#00b894", "D"), "natural_gas": ("#6a4ce2", "^"),
                "combustion": ("#666666", "v"), "prior_cell": ("#191919", "x")}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


# ------------------------------------------------------------ candidates
def latest(df, id_col, year_col):
    return df.sort_values(year_col).groupby(id_col, as_index=False).last()


def load_facilities():
    fac = latest(pd.read_csv(GHGRP_FAC), "facility_id", "year")[["facility_id", "facility_name", "latitude", "longitude"]]
    rows = []
    for name, sector, yc in (("GHGRP_landfills", "landfill", "year"), ("GHGRP_wastewater", "wastewater", "reporting_year"),
                             ("GHGRP_combustion_emissions", "combustion", "year")):
        e = latest(pd.read_parquet(f"{M3T_DATA}/{name}.parquet"), "facility_id", yc)
        e = e.drop(columns=[c for c in ("facility_name",) if c in e]).merge(fac, on="facility_id", how="inner")
        for r in e.itertuples():
            rows.append(dict(source=f"GHGRP {sector}", sector=sector, name=r.facility_name, lat=r.latitude,
                             lon=r.longitude, t_ch4_yr=float(r.ghg_quantity), id=str(r.facility_id)))
    ghg_ids = {r["id"] for r in rows if r["sector"] == "landfill"}
    for r in pd.read_parquet(f"{M3T_DATA}/LMOP_data.parquet").dropna(subset=["Latitude", "Longitude"]).itertuples():
        gid = getattr(r, "_1", None)
        if gid is not None and str(int(gid)) in ghg_ids if pd.notna(gid) else False:
            continue
        rows.append(dict(source="LMOP", sector="landfill", name=r._4, lat=r.Latitude, lon=r.Longitude,
                         t_ch4_yr=np.nan, id=""))
    for r in pd.read_parquet(f"{M3T_DATA}/CWNS_2022.parquet").dropna(subset=["LATITUDE", "LONGITUDE"]).itertuples():
        rows.append(dict(source="CWNS", sector="wastewater", name=r.FACILITY_NAME, lat=r.LATITUDE, lon=r.LONGITUDE,
                         t_ch4_yr=np.nan, id=""))
    dmr = pd.read_csv(DMR).dropna(subset=["Facility_Latitude", "Facility_Longitude"])
    dmr = dmr.sort_values("year").groupby(["Facility_Name", "Facility_Latitude", "Facility_Longitude"], as_index=False).last()
    for r in dmr.itertuples():
        rows.append(dict(source="DMR", sector="wastewater", name=r.Facility_Name, lat=r.Facility_Latitude,
                         lon=r.Facility_Longitude, t_ch4_yr=np.nan, id=f"flow {r.Average_Daily_Flow__MGD_:.1f} MGD"))
    for r in pd.read_parquet(f"{M3T_DATA}/HIFLD_NG_data.parquet").dropna(subset=["LATITUDE", "LONGITUDE"]).itertuples():
        rows.append(dict(source="HIFLD NG", sector="natural_gas", name=r.NAME, lat=r.LATITUDE, lon=r.LONGITUDE,
                         t_ch4_yr=np.nan, id=""))
    df = pd.DataFrame(rows)
    df = df[(df.lat >= DOMAIN[0]) & (df.lat <= DOMAIN[1]) & (df.lon >= DOMAIN[2]) & (df.lon <= DOMAIN[3])]
    df = df[~((df.sector == "combustion") & (df.t_ch4_yr < 10))]          # only sizeable combustion CH4
    return df.reset_index(drop=True)


def load_prior_cells(view):
    rows = []
    for c, dens in view.group_prior.items():
        field = np.zeros(view.grid.shape); field.reshape(-1)[view.active] = dens
        thr = np.quantile(dens[dens > 0], 0.995) if (dens > 0).any() else np.inf
        peak = (field == maximum_filter(field, size=3)) & (field >= thr)
        for i, j in zip(*np.nonzero(peak)):
            rows.append(dict(source="prior cell", sector="prior_cell",
                             name=f"M3T {c} ({view.grid.lat[i]:.3f},{view.grid.lon[j]:.3f})", lat=view.grid.lat[i],
                             lon=view.grid.lon[j], density=field[i, j],
                             t_ch4_yr=field[i, j] * cell_areas_m2(view.grid)[i, j] / T_TO_UMOL_S, id=c))
    return pd.DataFrame(rows)


# ------------------------------------------------------------ blobs
def find_blobs(view, k):
    r = view.resid
    ids, t = view.legs(FLIGHT_DATA_DIR)
    fl = view.flight
    enh = view.receptors["enhancement"]; pm = view.receptors["prior_modeled"]
    blobs = []
    for f, fid in enumerate(view.flight_ids):
        idx = np.flatnonzero(fl == f)
        idx = idx[np.argsort(t[idx], kind="stable")]
        hp = r[idx] - median_filter(r[idx], size=15, mode="nearest")
        sig = 1.4826 * np.median(np.abs(hp - np.median(hp)))
        flag = np.abs(hp) > k * sig
        legs = ids[idx]
        pos = np.flatnonzero(flag)
        groups, cur = [], []
        for p in pos:
            if cur and (p - cur[-1] > 3 or legs[p] != legs[cur[-1]] or np.sign(hp[p]) != np.sign(hp[cur[-1]])):
                groups.append(cur); cur = []
            cur.append(p)
        if cur:
            groups.append(cur)
        hp_enh = enh[idx] - median_filter(enh[idx], size=15, mode="nearest")
        hp_pm = pm[idx] - median_filter(pm[idx], size=15, mode="nearest")
        for g in groups:
            g = np.arange(g[0], g[-1] + 1)
            members = idx[g]
            # displacement: lag maximising corr(observed, prior-modelled) high-passed enhancement
            w0, w1 = max(0, g[0] - 25), min(idx.size, g[-1] + 26)
            same = legs[w0:w1] == legs[g[0]]
            o, m = hp_enh[w0:w1][same], hp_pm[w0:w1][same]
            best_lag, best_c = 0, np.nan
            if o.size > 10 and np.std(m) > 0:
                cs = {L: np.corrcoef(o[max(0, L):o.size + min(0, L)], m[max(0, -L):m.size - max(0, L)])[0, 1]
                      for L in range(-8, 9)}
                best_lag = max(cs, key=lambda L: np.nan_to_num(cs[L], nan=-9)); best_c = cs[best_lag]
            peak_obs = hp_enh[g][np.argmax(np.abs(hp[g]))]
            peak_pm = np.max(np.abs(hp_pm[w0:w1][same])) if same.any() else np.nan
            la, lo = view.receptors["receptor_lat"][members], view.receptors["receptor_lon"][members]
            spacing = np.median(np.hypot(np.diff(la) * 111, np.diff(lo) * 111 * np.cos(np.radians(la.mean()))) ) \
                if members.size > 1 else 1.0
            blobs.append(dict(flight=fid, leg=int(legs[g[0]]), n=int(g.size),
                              kind="plume" if g.size >= 3 else "spike",
                              sign="+" if hp[g].mean() > 0 else "-",
                              peak_hp_ppm=float(hp[g][np.argmax(np.abs(hp[g]))]),
                              peak_sigma=float(np.abs(hp[g]).max() / sig),
                              lat=float(la.mean()), lon=float(lo.mean()),
                              t0_min=float((t[members].min() - t[idx].min()) / 60),
                              t1_min=float((t[members].max() - t[idx].min()) / 60),
                              obs_vs_prior_peak_ratio=float(abs(peak_obs) / peak_pm) if peak_pm else np.nan,
                              lag_km=float(best_lag * spacing), lag_corr=float(best_c),
                              members=members))
    return blobs


# ------------------------------------------------------------ footprints
def blob_footprint(fid, flight_local_idx):
    sel = flight_local_idx
    if sel.size > MAX_REC_PER_BLOB:
        sel = sel[np.linspace(0, sel.size - 1, MAX_REC_PER_BLOB).round().astype(int)]
    with netCDF4.Dataset(f"{JAC_DIR}/{fid}.nc") as ds:
        ds.set_auto_mask(False)
        F = np.zeros((ds.dimensions["emitter_lat"].size, ds.dimensions["emitter_lon"].size))
        for i in sel:
            F += np.asarray(ds["jacobian"][int(i)], dtype=float)
        lat = np.asarray(ds["emissions_lat"][:]); lon = np.asarray(ds["emissions_lon"][:])
    return F / sel.size, lat, lon


def assess(blob, F, glat, glon, cands, areas):
    lat0, lon0 = blob["lat"], blob["lon"]
    kx = 111.32 * np.cos(np.radians(lat0)); ky = 110.57
    # 90%-mass kernel
    flat = F.ravel(); order = np.argsort(flat)[::-1]
    cum = np.cumsum(flat[order]); tot = cum[-1]
    kcount = int(np.searchsorted(cum, 0.9 * tot) + 1)
    kmask = np.zeros(flat.size, bool); kmask[order[:kcount]] = True
    kthr = flat[order[kcount - 1]]
    kmask = kmask.reshape(F.shape)
    ki, kj = np.nonzero(kmask)
    ktree = cKDTree(np.c_[(glon[kj] - lon0) * kx, (glat[ki] - lat0) * ky])
    dlat, dlon = glat[1] - glat[0], glon[1] - glon[0]
    x = (cands.lon.to_numpy() - lon0) * kx; y = (cands.lat.to_numpy() - lat0) * ky
    near = np.hypot(x, y) <= 150
    c = cands[near].copy(); x, y = x[near], y[near]

    def sample(xx, yy):
        li = (yy / ky + lat0 - glat[0]) / dlat; lj = (xx / kx + lon0 - glon[0]) / dlon
        return map_coordinates(F, [li, lj], order=0, mode="constant", cval=0.0)

    J0 = sample(x, y)
    best = np.full(x.size, -1.0); bth = np.zeros(x.size); bst = np.ones(x.size)
    for th in ROT:
        a = np.radians(th)
        for s in STRETCH:   # footprint rotated by +th and stretched by s, sampled at the candidate
            xr = (np.cos(a) * x + np.sin(a) * y) / s; yr = (-np.sin(a) * x + np.cos(a) * y) / s
            v = sample(xr, yr)
            upd = v > best
            best[upd], bth[upd], bst[upd] = v[upd], th, s
    ci = np.clip(np.round((c.lat.to_numpy() - glat[0]) / dlat).astype(int), 0, glat.size - 1)
    cj = np.clip(np.round((c.lon.to_numpy() - glon[0]) / dlon).astype(int), 0, glon.size - 1)
    in_kernel = kmask[ci, cj]
    d_kernel = ktree.query(np.c_[x, y])[0]
    rec_xy = np.c_[(blob["rec_lon"] - lon0) * kx, (blob["rec_lat"] - lat0) * ky]
    d_track = cKDTree(rec_xy).query(np.c_[x, y])[0]
    dens = np.where(c.sector == "prior_cell", c.get("density", np.nan),
                    c.t_ch4_yr.to_numpy() * T_TO_UMOL_S / areas[ci, cj])
    c["J_nominal"] = J0; c["contrib_nominal_ppm"] = J0 * dens
    c["J_perturbed_max"] = best; c["contrib_perturbed_ppm"] = best * dens
    c["rotation_deg"] = bth; c["stretch"] = bst
    c["dist_kernel_km"] = d_kernel; c["dist_track_km"] = d_track
    near_k = (~in_kernel) & ((best >= kthr) | (d_kernel <= 5))
    nearby = (~in_kernel) & (~near_k) & (d_track <= 10)
    c["class"] = np.select([in_kernel, near_k, nearby], ["in kernel", "near kernel", "nearby"], "")
    c = c[c["class"] != ""]
    c["rank_score"] = np.where(c["class"] == "in kernel", c.contrib_nominal_ppm.fillna(0) + 1e-9 * c.J_nominal,
                               c.contrib_perturbed_ppm.fillna(0) + 1e-9 * c.J_perturbed_max)
    return c, kmask, kthr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--k", type=float, default=4.0)
    ap.add_argument("--flights", default=None); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    view = BundleView(CONTROL)
    blobs = find_blobs(view, a.k)
    if a.flights:
        blobs = [b for b in blobs if b["flight"] in a.flights.split(",")]
    print(f"{len(blobs)} blobs ({sum(b['kind'] == 'plume' for b in blobs)} plume-like) at {a.k} robust σ")
    fac = load_facilities(); pc = load_prior_cells(view)
    cands = pd.concat([fac, pc], ignore_index=True)
    print(f"{len(fac)} facilities ({fac.source.value_counts().to_dict()}), {len(pc)} inventory hot cells")
    areas = cell_areas_m2(view.grid)
    fl = view.flight
    rows_c, keep_fp = [], {}
    for bi, b in enumerate(blobs):
        b["id"] = f"{b['flight']}#{bi}"
        f = view.flight_ids.index(b["flight"])
        local = np.flatnonzero(fl == f)                  # flight-file receptor order = bundle order
        loc_idx = np.searchsorted(local, b["members"])
        b["rec_lat"] = view.receptors["receptor_lat"][b["members"]]
        b["rec_lon"] = view.receptors["receptor_lon"][b["members"]]
        F, glat, glon = blob_footprint(b["flight"], loc_idx)
        c, kmask, kthr = assess(b, F, glat, glon, cands, areas)
        c.insert(0, "blob", b["id"])
        rows_c.append(c)
        top = c.sort_values("rank_score", ascending=False)
        def fmt(cl):
            t = top[top["class"] == cl].head(3)
            return "; ".join(f"{r.source} {str(r.name)[:28]} ({r.dist_track_km:.0f} km"
                             + (f", {r.contrib_nominal_ppm if cl == 'in kernel' else r.contrib_perturbed_ppm:.3f} ppm" if np.isfinite(
                                 r.contrib_nominal_ppm if cl == 'in kernel' else r.contrib_perturbed_ppm) else "")
                             + (f", rot {r.rotation_deg:+.0f}°×{r.stretch:g}" if cl == "near kernel" else "") + ")"
                             for r in t.itertuples()) or "-"
        print(f"{b['id']:14s} {b['kind']:5s} {b['sign']} n={b['n']:2d} peak {b['peak_hp_ppm']:+.3f} ppm "
              f"({b['peak_sigma']:.1f}σ) leg {b['leg']} @({b['lat']:.3f},{b['lon']:.3f}) lag {b['lag_km']:+.0f} km "
              f"r={b['lag_corr']:.2f}\n     IN: {fmt('in kernel')}\n     NEAR: {fmt('near kernel')}", flush=True)
        if b["kind"] == "plume":
            keep_fp[b["id"]] = (np.where(F > 0, F, np.nan), glat, glon, kmask, top)
    bl = pd.DataFrame([{k: v for k, v in b.items() if k not in ("members", "rec_lat", "rec_lon")} for b in blobs])
    bl.to_csv(f"{OUT}/blobs.csv", index=False)
    cand = pd.concat(rows_c, ignore_index=True) if rows_c else pd.DataFrame()
    if not cand.empty:   # keep the 20 best-ranked candidates per blob and class
        cand = (cand.sort_values("rank_score", ascending=False)
                .groupby(["blob", "class"], sort=False).head(20).sort_values(["blob", "class", "rank_score"],
                                                                              ascending=[True, True, False]))
    cand.to_csv(f"{OUT}/candidates.csv", index=False)

    # per-flight overview maps
    r = view.resid
    for f, fid in enumerate(view.flight_ids):
        m = fl == f
        fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
        sc = ax.scatter(view.receptors["receptor_lon"][m], view.receptors["receptor_lat"][m], s=4, c=r[m],
                        cmap=DIV, norm=TwoSlopeNorm(0, -0.08, 0.08), lw=0, zorder=2)
        fb = bl[bl.flight == fid]
        for b in fb.itertuples():
            ax.scatter(b.lon, b.lat, s=60 + 40 * b.n, facecolor="none",
                       edgecolor=INK if b.kind == "plume" else INK2, lw=1.4 if b.kind == "plume" else 0.8, zorder=4)
        if not cand.empty:
            cc = cand[cand.blob.str.startswith(fid + "#") & cand["class"].isin(["in kernel", "near kernel"])]
            cc = cc.drop_duplicates(subset=["name", "lat", "lon"])
            for sec, (col, mk) in SECTOR_STYLE.items():
                s = cc[cc.sector == sec]
                ax.scatter(s.lon, s.lat, c=col, marker=mk, s=30, lw=0.6 if mk == "x" else 0, zorder=3,
                           label=f"{sec.replace('_', ' ')} candidate ({len(s)})")
        ax.set_aspect(1 / np.cos(np.radians(40.7)))
        ax.set_title(f"{fid}: residual, blobs (black = plume, grey = spike), in/near-kernel candidates",
                     fontsize=9, color=INK, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, extend="both"); cb.set_label("posterior residual (ppm)", fontsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(color=GRID, lw=0.5)
        fig.savefig(f"{OUT}/blobs_{fid}.png", dpi=130); plt.close(fig)

    # top plume blobs: footprint + kernel + candidates
    top_ids = bl[bl.kind == "plume"].assign(a=lambda d: d.peak_sigma).sort_values("a", ascending=False).id.head(9)
    if len(top_ids):
        nc = 3; nr = int(np.ceil(len(top_ids) / nc))
        fig, axs = plt.subplots(nr, nc, figsize=(15, 4.8 * nr), constrained_layout=True, squeeze=False)
        for ax, bid in zip(axs.ravel(), top_ids):
            F, glat, glon, kmask, top = keep_fp[bid]
            b = bl.set_index("id").loc[bid]
            box = (np.abs(glat - b.lat) < 0.7)[:, None] & (np.abs(glon - b.lon) < 0.9)[None, :]
            ii, jj = np.nonzero(box)
            sl = (slice(ii.min(), ii.max() + 1), slice(jj.min(), jj.max() + 1))
            ax.pcolormesh(glon[sl[1]], glat[sl[0]], F[sl], norm=LogNorm(vmin=np.nanmax(F) * 1e-4, vmax=np.nanmax(F)),
                          cmap="Greys", shading="auto")
            ax.contour(glon[sl[1]], glat[sl[0]], kmask[sl].astype(float), levels=[0.5], colors=["#257de0"], linewidths=1)
            rec = blobs[[x["id"] for x in blobs].index(bid)]
            ax.plot(rec["rec_lon"], rec["rec_lat"], "-", color="#b52b2c" if b.sign == "+" else "#1757ac", lw=3)
            for cl, ec in (("in kernel", INK), ("near kernel", INK2)):
                s = top[top["class"] == cl].head(6)
                for r_ in s.itertuples():
                    col, mk = SECTOR_STYLE[r_.sector]
                    ax.scatter(r_.lon, r_.lat, c=col, marker=mk, s=40, edgecolor=ec if mk != "x" else None, lw=0.8)
                    ax.annotate(str(r_.name)[:22], (r_.lon, r_.lat), fontsize=6, xytext=(3, 2), textcoords="offset points")
            ax.set_xlim(b.lon - 0.9, b.lon + 0.9); ax.set_ylim(b.lat - 0.7, b.lat + 0.7)
            ax.set_aspect(1 / np.cos(np.radians(b.lat)))
            ax.set_title(f"{bid} {b.sign} {b.peak_hp_ppm:+.3f} ppm, n={b.n}, lag {b.lag_km:+.0f} km",
                         fontsize=8, color=INK, loc="left")
            ax.tick_params(labelsize=7)
        for ax in axs.ravel()[len(top_ids):]:
            ax.axis("off")
        fig.suptitle("Strongest plume-like blobs: mean footprint (grey, log), 90% kernel (blue), track segment, "
                     "candidates (black edge = in kernel, grey = near)", fontsize=9, x=0.01, ha="left")
        fig.savefig(f"{OUT}/top_blobs.png", dpi=130); plt.close(fig)
    print(f"wrote {OUT}/blobs.csv, candidates.csv, blobs_<flight>.png, top_blobs.png")


if __name__ == "__main__":
    main()
