#!/usr/bin/env python3
"""Per-flight residual figures highlighting the legs dropped in the
leg-exclusion runs (RESIDUAL_INVESTIGATION.md §32).

For each flight, three panels:
  (a) map of the all-legs M3T posterior residual, dropped legs haloed
      (orange = |z|>5, dropped in both exclusion runs; violet = 3<|z|<=5,
      dropped only in the |z|>3 run), each labelled with leg id and z;
  (b) map of the |z|>5-excluded run's posterior residual on the receptors it
      kept (dropped receptors in light grey);
  (c) residual vs elapsed time (all-legs run), dropped legs shaded, leg-mean
      residual drawn as a step line.

Leg ids/z come from the same detect_legs segmentation and §24 leg-mean z-test
as scripts/inventory_comparison.py (figures/inventory_comparison/leg_tests.csv).

Run from bayes_opt/:  python scripts/plot_dropped_legs.py
Outputs: figures/exclude_legs/dropped_legs_<flight>.png and
         figures/exclude_legs/dropped_legs_overview.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inventory_comparison as IC  # noqa: E402  (Bundle, detect_legs, receptor times)

ALL = "runs/inv_m3t_6flight"
EX5 = "runs/m3t_exlegs_z5_6flight"
LEG_CSV = "figures/inventory_comparison/leg_tests.csv"
OUT = "figures/exclude_legs"

# reference palette: diverging blue<->red with grey midpoint; categorical slots
DIV = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#b52b2c"])
C_Z5, C_Z3 = "#f47230", "#6a4ce2"       # orange (slot 2), violet (slot 7)
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
VLIM = 0.08  # ppm, symmetric colour limit


def leg_ids(b, fid):
    """detect_legs ids for this flight's receptors (bundle order) + elapsed time."""
    fm = b.flight_mask(fid)
    lat = b.receptors["receptor_lat"][fm]
    lon = b.receptors["receptor_lon"][fm]
    t = IC._load_receptor_time(fid, IC.FLIGHT_DATA_DIR, lat, lon)
    o = np.argsort(t, kind="stable")
    cfg = b.cfg
    ids_sorted = IC.detect_legs(
        lat[o], lon[o], np.asarray(t)[o],
        gap_seconds=cfg.get_float("background", "leg_gap_seconds", default=8.0),
        min_leg_size=int(cfg.get_float("background", "leg_min_size", default=10)),
        axis_deg=cfg.get_float("background", "leg_axis_deg", default=45.0))
    ids = np.empty(fm.sum(), dtype=int)
    ids[o] = ids_sorted
    return fm, lat, lon, np.asarray(t), ids


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def draw_flight(axs, fid, b_all, b_ex, legs_tab):
    fm, lat, lon, t, ids = leg_ids(b_all, fid)
    r_all = b_all.resid[fm]
    kept5 = b_ex.good[b_ex.flight_mask(fid)]
    r_ex = b_ex.resid[b_ex.flight_mask(fid)]
    tab = legs_tab[legs_tab.flight.astype(str) == fid].set_index("leg")
    z = {int(k): float(v) for k, v in tab.post_z.items()}
    drop5 = {l for l, v in z.items() if abs(v) > 5}
    drop3 = {l for l, v in z.items() if 3 < abs(v) <= 5}
    norm = TwoSlopeNorm(0, -VLIM, VLIM)
    tmin = (t - t.min()) / 60.0

    # (a) all-legs residual map with halos on dropped legs
    ax = axs[0]
    for legset, col in ((drop5, C_Z5), (drop3, C_Z3)):
        m = np.isin(ids, sorted(legset))
        ax.scatter(lon[m], lat[m], s=34, c=col, lw=0, zorder=1)
    sc = ax.scatter(lon, lat, s=7, c=r_all, cmap=DIV, norm=norm, lw=0, zorder=2)
    for k, l in enumerate(sorted(drop5 | drop3)):
        m = ids == l
        # alternate NE / SW ends so labels on adjacent parallel legs don't collide
        sel = np.argmax(lat[m]) if k % 2 == 0 else np.argmin(lat[m])
        j = np.flatnonzero(m)[sel]
        off = (4, 2) if k % 2 == 0 else (-4, -2)
        ax.annotate(f"{l}: {z[l]:+.1f}", (lon[j], lat[j]), xytext=off, textcoords="offset points",
                    ha="left" if k % 2 == 0 else "right", va="bottom" if k % 2 == 0 else "top",
                    fontsize=7, color=INK, zorder=3,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    ax.set_title(f"{fid}: all legs (control)", fontsize=9, color=INK, loc="left")

    # (b) |z|>5-excluded run, kept receptors only
    ax = axs[1]
    ax.scatter(lon[~kept5], lat[~kept5], s=7, c="#cfcfcf", lw=0, zorder=1)
    ax.scatter(lon[kept5], lat[kept5], s=7, c=r_ex[kept5], cmap=DIV, norm=norm, lw=0, zorder=2)
    rms_all = np.sqrt(np.mean(r_all[kept5] ** 2)); rms_ex = np.sqrt(np.mean(r_ex[kept5] ** 2))
    ax.set_title(f"drop |z|>5 run: kept receptors (rms {rms_ex:.3f} vs {rms_all:.3f} ppm)",
                 fontsize=9, color=INK, loc="left")
    for a in axs[:2]:
        style(a)
        a.set_aspect(1 / np.cos(np.radians(np.nanmean(lat))))
        a.set_xlabel("lon", fontsize=8, color=INK2); a.set_ylabel("lat", fontsize=8, color=INK2)
    axs[1].set_xlim(axs[0].get_xlim()); axs[1].set_ylim(axs[0].get_ylim())

    # (c) along-track residual with shaded dropped legs and leg means
    ax = axs[2]
    for l in np.unique(ids):
        m = ids == l
        t0, t1 = tmin[m].min(), tmin[m].max()
        if l in drop5 or l in drop3:
            ax.axvspan(t0, t1, color=C_Z5 if l in drop5 else C_Z3, alpha=0.18, lw=0, zorder=0)
            ax.text((t0 + t1) / 2, 0.97, str(l), transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=7, color=INK)
        ax.plot([t0, t1], [r_all[m].mean()] * 2, color=INK, lw=2, solid_capstyle="round", zorder=3)
    ax.scatter(tmin, r_all, s=4, c=r_all, cmap=DIV, norm=norm, lw=0, zorder=2)
    ax.axhline(0, color=INK2, lw=0.8, zorder=1)
    ax.set_ylim(-0.15, 0.15)
    ax.set_xlabel("minutes since first receptor", fontsize=8, color=INK2)
    ax.set_ylabel("posterior residual (ppm)", fontsize=8, color=INK2)
    ax.set_title("along track: shaded = dropped, bars = leg mean", fontsize=9, color=INK, loc="left")
    style(ax)
    return sc


def legend_handles():
    return [Patch(color=C_Z5, alpha=0.6, label="dropped in both runs (|z| > 5)"),
            Patch(color=C_Z3, alpha=0.6, label="dropped only in |z| > 3 run"),
            Line2D([], [], color=INK, lw=2, label="leg-mean residual"),
            Line2D([], [], marker="o", ls="", color="#cfcfcf", label="not in fit (panel b)")]


def main():
    os.makedirs(OUT, exist_ok=True)
    b_all, b_ex = IC.Bundle("m3t", ALL), IC.Bundle("ex_z5", EX5)
    legs = pd.read_csv(LEG_CSV)
    legs = legs[legs.bundle == "m3t"]
    fids = b_all.flight_ids

    def finish(fig, sc, axes_for_cbar):
        cb = fig.colorbar(sc, ax=axes_for_cbar, orientation="horizontal", shrink=0.5,
                          pad=0.02, aspect=40, extend="both")
        cb.set_label("posterior residual (ppm), panels a-b", fontsize=8, color=INK2)
        cb.ax.tick_params(labelsize=7, colors=INK2)

    for fid in fids:
        fig, axs = plt.subplots(1, 3, figsize=(18, 6.4), gridspec_kw=dict(width_ratios=[1, 1, 1.1]),
                                constrained_layout=True)
        sc = draw_flight(axs, fid, b_all, b_ex, legs)
        finish(fig, sc, axs[:2])
        fig.legend(handles=legend_handles(), loc="outside lower center", ncol=4, fontsize=8, frameon=False)
        fig.savefig(f"{OUT}/dropped_legs_{fid}.png", dpi=150)
        plt.close(fig)
        print("wrote", f"{OUT}/dropped_legs_{fid}.png")

    fig, axs = plt.subplots(len(fids), 3, figsize=(18, 5.6 * len(fids)),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.1]), constrained_layout=True)
    for row, fid in zip(axs, fids):
        sc = draw_flight(row, fid, b_all, b_ex, legs)
    finish(fig, sc, axs[-1, :2])
    fig.legend(handles=legend_handles(), loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.savefig(f"{OUT}/dropped_legs_overview.png", dpi=110)
    print("wrote", f"{OUT}/dropped_legs_overview.png")


if __name__ == "__main__":
    main()
