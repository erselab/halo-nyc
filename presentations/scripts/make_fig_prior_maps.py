"""Prior emission maps: total CH4 flux density of the three prior inventories.

Inputs: bayes_opt/runs/{inv_edgar_6flight, inv_epa_6flight, inv_m3t_6flight}/fields.nc
        (groupprior_* = each inventory's sector priors as the inversion used them,
        regridded onto the inversion grid; summed to the total; µmol m⁻² s⁻¹).
        Prior NYC-box and core totals from bayes_opt/figures/m6/priors_m6.csv.
Boxes: the inversion core domain ([domain] bbox, 39.9-42.1 N, 76.9-72.5 W) and the
       NYC box used for the regional totals (halo_oe.posthoc.DEFAULT_REGIONS).
M3T is the Pitt et al. (2024) NYC inventory as used here (see M3T_PRIOR.md).
Output: fig_prior_emission_maps.png/.pdf
"""
import netCDF4
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import FIGDATA, REPO, apply_figure_style, draw_basemap, ne_layers, outdir_from_args, projections, save

RUNS = REPO / "bayes_opt" / "runs"
INV = [("EDGAR (2022)", "inv_edgar_6flight", "EDGAR"),
       ("EPA gridded (2020)", "inv_epa_6flight", "EPA (GEPA)"),
       ("M3T (Pitt et al., 2024)", "inv_m3t_6flight", "M3T (control)")]
CORE = (39.9, 42.1, -76.9, -72.5)          # lat0, lat1, lon0, lon1
NYC = (40.4, 41.1, -74.3, -73.5)
EXT = [-77.15, -72.25, 39.75, 42.25]
CLIP = (-77.8, 39.3, -71.6, 42.7)
VMAX = 0.2


def total_field(bundle):
    with netCDF4.Dataset(RUNS / bundle / "fields.nc") as ds:
        lat, lon = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
        active = np.asarray(ds["active"][:])
        tot = sum(np.ma.filled(ds[v][:], 0.0) for v in ds.variables if v.startswith("groupprior_"))
    full = np.full(lat.size * lon.size, np.nan)
    full[active] = tot
    full = full.reshape(lat.size, lon.size)
    i = (lat >= EXT[2] - 0.05) & (lat <= EXT[3] + 0.05)
    j = (lon >= EXT[0] - 0.05) & (lon <= EXT[1] + 0.05)
    return lat[i], lon[j], full[np.ix_(i, j)]


def box(ax, b, pc, **kw):
    ax.add_patch(Rectangle((b[2], b[0]), b[3] - b[2], b[1] - b[0], transform=pc, fill=False, zorder=6, **kw))


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(11, 9.5, 9))
    pc, proj = projections()
    layers = ne_layers(CLIP)
    tot = pd.read_csv(FIGDATA / "m6/priors_m6.csv").set_index("prior")
    fig = plt.figure(figsize=(15, 4.15))
    gs = fig.add_gridspec(1, 3, wspace=0.05, left=0.01, right=0.93, top=0.84, bottom=0.12)
    cmap = plt.get_cmap("hot_r").copy()
    cmap.set_bad("none")
    for k, (title, bundle, key) in enumerate(INV):
        ax = fig.add_subplot(gs[0, k], projection=proj)
        draw_basemap(ax, layers, EXT, pc, gridlines=([-77, -76, -75, -74, -73], [40, 41, 42]), star=False)
        lat, lon, f = total_field(bundle)
        f = np.where(f > 0, f, np.nan)
        im = ax.pcolormesh(lon, lat, f, transform=pc, cmap=cmap, vmin=0, vmax=VMAX, shading="nearest",
                           rasterized=True, zorder=1)
        ax.add_geometries(layers["coast"], pc, facecolor="none", edgecolor="#555555", lw=0.6, zorder=2)
        box(ax, CORE, pc, ec="#0072B2", lw=1.6, ls="-")
        box(ax, NYC, pc, ec="#1b1b1b", lw=1.6, ls="--")
        r = tot.loc[key]
        ax.set_title(title, loc="center", fontweight="bold", fontsize=12.5, pad=18)
        ax.text(0.5, 1.012, f"NYC box {r['prior:nyc_box:total']:.0f}, core {r['prior:core:total']:.0f} Gg yr$^{{-1}}$",
                transform=ax.transAxes, ha="center", va="bottom", fontsize=10, color="#333333")
    cax = ax.inset_axes([1.03, 0.0, 0.035, 1.0])
    cb = fig.colorbar(im, cax=cax, extend="max")
    cb.set_label("CH$_4$ flux (µmol m$^{-2}$ s$^{-1}$)")
    fig.legend(handles=[plt.Line2D([], [], color="#0072B2", lw=1.6, label="inversion core domain"),
                        plt.Line2D([], [], color="#1b1b1b", lw=1.6, ls="--", label="NYC box (regional totals)")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.66, -0.02))
    fig.text(0.01, -0.01, "Priors as used by the inversion (regridded to its grid); emissions are time invariant.",
             fontsize=9, color="0.4")
    save(fig, out, "fig_prior_emission_maps")


if __name__ == "__main__":
    main()
