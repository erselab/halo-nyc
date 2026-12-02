#!/usr/bin/env python3
"""Which HALO receptors define the background, and where are they relative to the towers?

The HALO background (reference run) is a lower-envelope plane per flight
(halo_oe.background.fit_lower_envelope_surface): fitted only to "domain-insensitive"
receptors (the lowest 50% of the per-receptor Jacobian sum over the core,
[background] domain_sensitivity_quantile = 0.5), iteratively keeping the lowest 25% of
residuals (envelope_quantile, n_iter = 5); per-leg offsets are then the 25th percentile of
the residual over each leg's insensitive receptors. This recomputes the domain
sensitivity (streams each flight's Jacobian once; cached in
<bundle>/domain_sensitivity.npz), replicates the fit, checks it reproduces the saved
background, and maps the defining receptors against the tower sites. It also evaluates
the HALO background plane at each rural tower's position.

Run from bayes_opt/:  python scripts/halo_background_points.py
Outputs: figures/tower_evaluation/halo_background_points.png/.pdf, halo_background_points.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import netCDF4
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402
from halo_oe.background import polynomial_design, domain_insensitive_mask  # noqa: E402
from adapters.jacobian_operator import JacobianFile  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
JAC_DIR = "/scratch/scrowel3_lab/halo-nyc/stilt/harvard_jacobians"
OUT = "figures/tower_evaluation"
TOWERS = {"SNJ": (41.143556, -74.538718, "rural"), "HCT": (41.433705, -72.945224, "rural"),
          "LDEO": (41.00218, -73.90966, "rural"), "MNY": (40.74953, -73.63839, "urban"),
          "ASRC": (40.81534, -73.95033, "urban"), "Rutgers": (40.46228, -74.42932, "urban")}
NYC = (40.4, 41.1, -74.3, -73.5)
INK, INK2 = "#191919", "#666666"


def sensitivities(v):
    path = f"{CONTROL}/domain_sensitivity.npz"
    if os.path.exists(path):
        z = np.load(path)
        return {f: z[f] for f in v.flight_ids}
    out = {}
    for fid in v.flight_ids:
        jf = JacobianFile(f"{JAC_DIR}/{fid}.nc")
        out[fid] = jf.receptor_column_sums(v.active, row_chunk=16)["uniform"]["inside"]
        jf.close()
        print(f"  sensitivity for {fid}", flush=True)
    np.savez(path, **out)
    return out


def envelope(lat, lon, value, fit_mask, degree=1, quantile=0.25, n_iter=5):
    """Exact replica of fit_lower_envelope_surface that also returns the final keep set."""
    x, y = lat - lat.mean(), lon - lon.mean()
    D = polynomial_design(x, y, degree)
    keep = fit_mask.copy()
    c, *_ = np.linalg.lstsq(D[keep], value[keep], rcond=None)
    for _ in range(n_iter):
        resid = value - D @ c
        thr = np.quantile(resid[fit_mask], quantile)
        nk = fit_mask & (resid <= thr)
        if nk.sum() < D.shape[1] + 1:
            break
        keep = nk
        c, *_ = np.linalg.lstsq(D[keep], value[keep], rcond=None)
    return c, D, keep, (lat.mean(), lon.mean())


def main():
    os.makedirs(OUT, exist_ok=True)
    v = BundleView(CONTROL); r = v.receptors; cfg = v.cfg
    q = cfg.get_float("background", "domain_sensitivity_quantile")
    eq = cfg.get_float("background", "envelope_quantile")
    nit = cfg.get_int("background", "n_iter")
    deg = cfg.get_int("background", "degree")
    with netCDF4.Dataset(f"{CONTROL}/fields.nc") as ds:
        bc = np.asarray(ds["bc"][:])
    sens = sensitivities(v)
    rows, per = [], {}
    for i, fid in enumerate(v.flight_ids):
        m = v.flight == i
        lat, lon = r["receptor_lat"][m], r["receptor_lon"][m]
        obs = r["receptor_obs"][m]
        fm = domain_insensitive_mask(sens[fid], q)
        c, D, keep, (la0, lo0) = envelope(lat, lon, obs, fm, deg, eq, nit)
        plane = D @ c
        saved_plane = r["receptor_background"][m] - r["receptor_background_offset"][m]
        err = np.abs(plane - saved_plane).max() * 1e3
        per[fid] = dict(lat=lat, lon=lon, fm=fm, keep=keep)
        row = dict(flight=fid, n=int(m.sum()), n_insensitive=int(fm.sum()), n_envelope=int(keep.sum()),
                   check_max_abs_diff_ppb=err,
                   envelope_lat_mean=lat[keep].mean(), envelope_lon_mean=lon[keep].mean(),
                   envelope_frac_in_nyc_box=np.mean((lat[keep] >= NYC[0]) & (lat[keep] <= NYC[1]) &
                                                    (lon[keep] >= NYC[2]) & (lon[keep] <= NYC[3])))
        for s, (tla, tlo, kind) in TOWERS.items():
            dkm = np.hypot((lat[keep] - tla) * 110.57, (lon[keep] - tlo) * 111.32 * np.cos(np.radians(tla)))
            row[f"nearest_envelope_km_{s}"] = dkm.min()
            if kind == "rural":   # plane (+ mean leg offset + per-flight offset) evaluated at the tower position
                Dt = polynomial_design(np.array([tla - la0]), np.array([tlo - lo0]), deg)
                row[f"halo_plane_at_{s}_ppb"] = float((Dt @ c)[0]) * 1e3
                row[f"halo_bg_at_{s}_ppb"] = (float((Dt @ c)[0]) + r["receptor_background_offset"][m].mean() + bc[i]) * 1e3
                row[f"{s}_inside_track_hull"] = bool((lat.min() <= tla <= lat.max()) and (lon.min() <= tlo <= lon.max()))
        rows.append(row)
        print(f"  {fid}: replica vs saved plane max |diff| {err:.2e} ppb; insensitive {fm.sum()}, envelope {keep.sum()}",
              flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(f"{OUT}/halo_background_points.csv", index=False)
    pd.set_option("display.width", 250)
    print(t[["flight", "n", "n_insensitive", "n_envelope", "envelope_lat_mean", "envelope_lon_mean",
             "envelope_frac_in_nyc_box"] + [f"nearest_envelope_km_{s}" for s in TOWERS]].round(2).to_string(index=False))
    print(t[["flight"] + [c for c in t.columns if c.startswith(("halo_bg_at", "halo_plane_at"))] +
            [c for c in t.columns if c.endswith("inside_track_hull")]].round(1).to_string(index=False))

    # map
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "presentations", "scripts"))
    try:
        from _common import projections, ne_layers, draw_basemap
        pc, proj = projections(); layers = ne_layers((-75.9, 39.6, -71.5, 42.3)); geo = True
    except Exception:
        geo = False
    fig = plt.figure(figsize=(16, 9.5), constrained_layout=True)
    for k, fid in enumerate(v.flight_ids):
        p = per[fid]
        ax = fig.add_subplot(2, 3, k + 1, projection=proj if geo else None)
        kw = dict(transform=pc) if geo else {}
        if geo:
            draw_basemap(ax, layers, [-75.4, -72.4, 40.15, 41.65], pc, star=False)
        ax.scatter(p["lon"], p["lat"], s=2, color="#cfcfcf", lw=0, label="all receptors", **kw)
        ax.scatter(p["lon"][p["fm"]], p["lat"][p["fm"]], s=3, color="#84b9f3", lw=0,
                   label="domain-insensitive (eligible)", **kw)
        ax.scatter(p["lon"][p["keep"]], p["lat"][p["keep"]], s=6, color="#0e3d7e", lw=0,
                   label="lower envelope (defines the plane)", **kw)
        ax.add_patch(Rectangle((NYC[2], NYC[0]), NYC[3] - NYC[2], NYC[1] - NYC[0], fill=False, ec=INK2, lw=0.8,
                               ls="--", **kw))
        for s, (tla, tlo, kind) in TOWERS.items():
            ax.plot(tlo, tla, "^" if kind == "rural" else "o", ms=8, mfc="#b52b2c" if kind == "rural" else "#f47230",
                    mec="white", mew=0.8, zorder=6, **kw)
            ax.text(tlo + 0.04, tla + 0.03, s, fontsize=7, zorder=7, **kw)
        ax.set_title(f"{fid}: {p['keep'].sum()} envelope points of {p['fm'].sum()} eligible", fontsize=9, loc="left")
        if not geo:
            ax.set_xlim(-75.4, -72.4); ax.set_ylim(40.15, 41.65); ax.set_aspect(1 / np.cos(np.radians(40.9)))
    h, l = fig.axes[0].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="^", ls="", mfc="#b52b2c", mec="white", ms=8),
          plt.Line2D([], [], marker="o", ls="", mfc="#f47230", mec="white", ms=8),
          plt.Line2D([], [], color=INK2, ls="--")]
    l += ["rural tower (background sites)", "urban tower", "NYC box"]
    fig.legend(h, l, loc="outside lower center", ncol=6, fontsize=8, frameon=False, markerscale=2)
    fig.suptitle("Receptors that define the HALO background plane vs tower locations", fontsize=10, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/halo_background_points.{ext}", dpi=140)
    print(f"wrote {OUT}/halo_background_points.png/.pdf, .csv")


if __name__ == "__main__":
    main()
