"""Fig 5 - excluding water-affected footprints.

Inputs: (a), (b) bayes_opt/figures/footprint_land_water_fractions.csv
            (columns water_frac, post_resid) + Natural Earth 1:10m layers
        (c), (d) values transcribed from RESIDUAL_INVESTIGATION.md §28.4 and §32.3.
        --variant m6: residuals are the M6 posterior residuals and (d) is re-solved under M6
        with and without >20% water footprints (bayes_opt/figures/m6/{receptors,
        water_exclusion}_m6.csv); (c) stays the reference §28.4 values.
Output: fig5_water_exclusion[_reference].png/.pdf
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import (COL, FL, SH, apply_figure_style, draw_basemap, load_receptors, ne_layers,
                     outdir_from_args, panel_letter, projections, save)

EXT = [-75.25, -72.2, 40.22, 41.62]
CLIP = (-75.85, 39.65, -71.6, 42.25)
EDGES = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 1.0]
MIDS = [0.01, 0.035, 0.075, 0.15, 0.25, 0.4]
# §28.4: within-leg water - land receptor offset (ppm), all p < 0.02
WATER_LAND = {"20230726_1": -0.0034, "20230726_2": 0.0043, "20230728_1": -0.0067,
              "20230728_2": -0.0169, "20230805": 0.0041, "20230809": 0.0146}
# §32.3: (RMS ppm, n receptors) baseline and with >20% water excluded
# (26 Jul #1 excluded-run RMS documented as 0.0297-0.0298; plotted as 0.02975)
BASE = {"20230726_1": (0.0288, 1271), "20230726_2": (0.0188, 1203), "20230728_1": (0.0341, 1138),
        "20230728_2": (0.0309, 1347), "20230805": (0.0156, 1530), "20230809": (0.0198, 1589)}
EXCL = {"20230726_1": (0.02975, 1098), "20230726_2": (0.0178, 925), "20230728_1": (0.0347, 777),
        "20230728_2": (0.0242, 870), "20230805": (0.0165, 786), "20230809": (0.0199, 1403)}


def main():
    global BASE, EXCL
    out = outdir_from_args(__doc__)
    if _common.variant() == "m6":
        w = pd.read_csv(_common.M6DATA / "water_exclusion_m6.csv").set_index("fid")
        BASE = {f: (w.loc[f, "rms_all"], int(w.loc[f, "n_all"])) for f in FL}
        EXCL = {f: (w.loc[f, "rms_excl"], int(w.loc[f, "n_excl"])) for f in FL}
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    apply_figure_style(sizes=(9, 8, 7))
    d = load_receptors()
    pc, proj = projections()
    layers = ne_layers(CLIP)
    d["rc"] = d.post_resid - d.groupby("fid").post_resid.transform("mean")
    d["wb"] = pd.cut(d.water_frac, EDGES, include_lowest=True)
    cats = list(d.wb.cat.categories)
    tab = d.groupby(["fid", "wb"], observed=True).agg(m=("rc", "mean"), n=("rc", "size")).reset_index()
    yy = np.arange(6)[::-1]

    fig = plt.figure(figsize=(7.4, 5.6))
    gs = fig.add_gridspec(2, 6, left=0.07, right=0.985, top=0.92, bottom=0.15, hspace=0.75, wspace=1.6)
    am = fig.add_subplot(gs[0, 0:3], projection=proj)
    a = fig.add_subplot(gs[0, 3:6])
    b = fig.add_subplot(gs[1, 0:3])
    c = fig.add_subplot(gs[1, 3:6])
    # (a) map of 28 Jul #2 water fraction
    draw_basemap(am, layers, EXT, pc, gridlines=([-75, -74, -73], [40.5, 41, 41.5]))
    s = d[d.fid == "20230728_2"]
    keep = s.water_frac <= 0.2
    sc = am.scatter(s.lon[keep], s.lat[keep], c=s.water_frac[keep], s=2.5, cmap="cividis", vmin=0, vmax=0.5,
                    transform=pc, lw=0, zorder=3, rasterized=True)
    am.scatter(s.lon[~keep], s.lat[~keep], c=s.water_frac[~keep], s=5, cmap="cividis", vmin=0, vmax=0.5,
               transform=pc, lw=0.35, edgecolors="k", zorder=4, rasterized=True)
    cb = fig.colorbar(sc, ax=am, orientation="horizontal", fraction=0.06, pad=0.04, aspect=30)
    cb.set_label("Footprint water fraction (outlined: > 20%, excluded)", fontsize=7)
    cb.ax.tick_params(labelsize=6)
    am.set_title(f"28 Jul (flight 2): {(~keep).sum()} of {len(s):,} receptors\nexceed 20% water and are excluded",
                 loc="left", fontsize=8)
    # (b) binned flight-demeaned residual vs water fraction
    for f in FL:
        t = tab[(tab.fid == f) & (tab.n >= 20)]
        a.plot([MIDS[cats.index(w)] for w in t.wb], t.m, "-o", color=COL[f], ms=3, lw=1.2, label=SH[f])
    a.axhline(0, color="0.6", lw=0.8, ls="--")
    a.axvline(0.2, color="0.3", lw=0.8, ls=":")
    a.text(0.21, 0.031, "exclusion\nthreshold", fontsize=6.5, va="top")
    a.set_xscale("log")
    a.set_xticks([0.01, 0.03, 0.1, 0.3])
    a.set_xticklabels(["1%", "3%", "10%", "30%"])
    a.minorticks_off()
    a.set_xlabel("Footprint water fraction (bin midpoint)")
    a.set_ylabel("Mean residual,\nflight-demeaned (ppm)")
    a.set_title("Residuals shift with water fraction,\nin opposite directions by flight", loc="left", fontsize=8)
    # (c) within-leg water - land offset
    for yi, f in zip(yy, FL):
        v = WATER_LAND[f]
        b.plot([0, v], [yi, yi], color=COL[f], lw=1.2)
        b.plot(v, yi, "o", color=COL[f], ms=5)
        b.text(v + (0.0015 if v > 0 else -0.0015), yi, f"{v:+.3f}", ha="left" if v > 0 else "right",
               va="center", fontsize=6.5)
    b.axvline(0, color="0.6", lw=0.8)
    b.set_xlim(-0.03, 0.025)
    b.set_xticks([-0.02, -0.01, 0, 0.01, 0.02])
    b.set_xticklabels(["−0.02", "", "0", "", "0.02"])
    b.set_yticks(yy)
    b.set_yticklabels([SH[f] for f in FL], fontsize=7)
    b.set_xlabel("Water − land receptor offset within\nthe same leg (ppm; all p < 0.02)")
    b.set_title("Every flight has a land/water\ncontrast within its legs", loc="left", fontsize=8)
    # (d) RMS before/after exclusion
    for yi, f in zip(yy, FL):
        r0, n0 = BASE[f]
        r1, n1 = EXCL[f]
        pct = 100 * (r1 - r0) / r0
        hl = f == "20230728_2"
        c.plot([r0, r1], [yi, yi], color=COL[f], lw=2.2 if hl else 1.2, zorder=1)
        c.plot(r0, yi, "o", mfc="white", mec=COL[f], ms=5)
        c.plot(r1, yi, "o", color=COL[f], ms=5)
        c.text(max(r0, r1) + 0.0013, yi, f"{pct:+.0f}%  ({100 * (n0 - n1) / n0:.0f}% dropped)", va="center",
               fontsize=6.3, fontweight="bold" if hl else "normal")
    c.set_yticks(yy)
    c.set_yticklabels([SH[f] for f in FL], fontsize=7)
    c.set_xlim(0.013, 0.052)
    c.set_ylim(-0.6, 6.3)
    c.set_xlabel("Residual RMS (ppm)")
    c.plot([], [], "o", mfc="white", mec="0.3", label="all receptors")
    c.plot([], [], "o", color="0.3", label="water > 20% excluded")
    c.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.06), ncol=2,
             columnspacing=0.6, handletextpad=0.2)
    p282 = 100 * (EXCL["20230728_2"][0] - BASE["20230728_2"][0]) / BASE["20230728_2"][0]
    c.set_title(f"Exclusion cuts RMS {-p282:.0f}% on 28 Jul #2"
                + (" (M6)" if _common.variant() == "m6" else "") + ";\nlittle effect elsewhere",
                loc="left", fontsize=8)
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=6.5, loc="lower left",
               bbox_to_anchor=(0.05, 0.0), ncol=6, columnspacing=1.0, handlelength=1.4)
    for ax, l in zip([am, a, b, c], "abcd"):
        panel_letter(ax, l)
    fig.canvas.draw()
    pa, cbp = am.get_position(), cb.ax.get_position()
    cb.ax.set_position([pa.x0, cbp.y0, pa.width, cbp.height])   # colorbar as wide as the map
    save(fig, out, "fig5_water_exclusion")


if __name__ == "__main__":
    main()
