"""Fig 6 - unexplained point sources.

Inputs: (a) bayes_opt/figures/emissions_point_source_audit_landfill.csv (§21),
            footprint_land_water_fractions.csv (receptor locations), Natural Earth layers;
            residual-cluster centroids from §9 and the §16 event location (constants below)
        (b) GHGRP reporting-status row counts (§21), (c) method-variant spread (§16).
Output: fig6_point_sources.png/.pdf

NOTE: the open-circle legend entry ("residual cluster with ~zero prior mass in
any sector") follows §9. RESIDUAL_INVESTIGATION.md §33.1 later found that these
clusters sit over 0.2-19x the median prior density, not over zero prior mass.
The label is kept so that this script reproduces the committed figure; change
CLUSTER_LABEL to update it.
"""
import warnings

import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (FIGDATA, apply_figure_style, draw_basemap, load_receptors, ne_layers,
                     outdir_from_args, panel_letter, projections, save)

EXT6 = [-77.2, -71.8, 39.4, 42.3]
CLIP6 = (-78, 39, -71, 43)
CORE = (-76.9, 39.9, 4.4, 2.2)          # inversion core: lon0, lat0, width, height (deg)
ALARM = "#B2182B"
# §9 residual-cluster centroids (lat, lon, flight)
CLUSTERS = [(40.51, -74.14, "28 Jul #2"), (40.69, -74.32, "5 Aug"), (40.72, -74.49, "9 Aug"),
            (40.58, -74.64, "9 Aug")]
CLUSTER_LABEL = "Residual cluster with\n~zero prior mass in\nany sector"
EVENT_728_1 = (-74.179, 40.556)          # §16 event where landfill method variants disagree 36x
# §21 GHGRP facility-table rows: STOPPED_REPORTING_VALID_REASON, _UNKNOWN_REASON
STATUS_ROWS = [20430, 757]
# §16 variant spread / unexplained gap: median and max of 14 events, 28 Jul #1 event
SPREAD = [(0.032, "median of 14 events", "0.3"), (0.22, "largest of 14 events", "0.3"),
          (4.9, "28 Jul #1 event", "#E69F00")]


def main():
    out = outdir_from_args(__doc__)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    apply_figure_style(sizes=(9, 8, 7))
    d = load_receptors()
    lf = pd.read_csv(FIGDATA / "emissions_point_source_audit_landfill.csv")
    pc, proj = projections()
    layers = ne_layers(CLIP6)
    rep, miss = lf[lf.represented], lf[~lf.represented]

    fig = plt.figure(figsize=(7.4, 7.0))
    am = fig.add_axes([0.03, 0.44, 0.66, 0.49], projection=proj)
    draw_basemap(am, layers, EXT6, pc, gridlines=([-77, -76, -75, -74, -73, -72], [40, 41, 42]), star=False)
    am.add_patch(Rectangle(CORE[:2], *CORE[2:], transform=pc, fill=False, ec="0.3", lw=0.9, ls="--", zorder=2))
    am.scatter(d.lon, d.lat, s=0.3, color="0.55", alpha=0.25, transform=pc, lw=0, zorder=1, rasterized=True)
    h = [am.scatter(rep.lon, rep.lat, s=14, marker="o", fc="#0072B2", ec="white", lw=0.4, transform=pc, zorder=4),
         am.scatter(miss.lon, miss.lat, s=34, marker="X", fc=ALARM, ec="white", lw=0.5, transform=pc, zorder=5),
         am.scatter([c[1] for c in CLUSTERS], [c[0] for c in CLUSTERS], s=60, marker="o", fc="none",
                    ec="#1b1b1b", lw=1.1, transform=pc, zorder=5),
         am.scatter(*EVENT_728_1, s=70, marker="D", fc="#E69F00", ec="#1b1b1b", lw=0.6, transform=pc, zorder=6)]
    # facility names as spelled in the audit table
    for nm, lab, dy in [("blydenbugh road landfill", "Blydenburgh Rd", -0.13),
                        ("town of smithtown municipal services facility", "Smithtown", 0.1)]:
        row = lf[lf.name == nm].iloc[0]
        am.text(row.lon + 0.08, row.lat + dy, lab, transform=pc, fontsize=6.3, color=ALARM, va="center", zorder=6)
    am.set_title(f"{len(miss)} of {len(lf)} GHGRP landfills in the prior domain are absent from the M3T prior",
                 loc="left", fontsize=8)
    h += [Line2D([], [], color="0.3", ls="--", lw=0.9), Line2D([], [], marker="o", ls="none", color="0.55", ms=2)]
    fig.legend(h, [f"Landfill in prior (n = {len(rep)})", f"Landfill missing from prior\n(n = {len(miss)})",
                   CLUSTER_LABEL, "28 Jul #1 event sensitive\nto landfill method", "Inversion core", "HALO receptors"],
               frameon=False, fontsize=6.8, loc="upper left", bbox_to_anchor=(0.71, 0.86), labelspacing=1.0,
               handletextpad=0.5)
    b = fig.add_axes([0.2, 0.08, 0.28, 0.25])
    c = fig.add_axes([0.71, 0.08, 0.27, 0.25])
    b.barh([1, 0], STATUS_ROWS, color=[ALARM, "#0072B2"], height=0.55)
    for y, v, t in zip([1, 0], STATUS_ROWS, ["no carry-forward:\ndropped from prior", "carried forward"]):
        b.text(v + 600, y, f"{v:,} ({100 * v / sum(STATUS_ROWS):.0f}%)\n{t}", va="center", fontsize=6.5)
    b.set_yticks([1, 0])
    b.set_yticklabels(['Stopped reporting,\n"valid reason"', 'Stopped reporting,\n"unknown reason"'], fontsize=7)
    b.set_xlim(0, 40000)
    b.set_ylim(-0.6, 1.6)
    b.set_xlabel("Rows in GHGRP facility table")
    b.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    b.set_title('Why: M3T carries forward only\n"unknown reason" non-reporters', loc="left", fontsize=8)
    for i, (v, _, col) in enumerate(SPREAD[::-1]):
        c.plot([0.01, v], [i, i], color="0.75", lw=1)
        c.plot(v, i, "o", color=col, ms=6, mec="#1b1b1b" if col != "0.3" else col, mew=0.6)
        c.text(v * 1.35, i, f"{v:g}×", va="center", fontsize=6.5)
    c.axvline(1, color="0.3", lw=0.8, ls=":")
    c.text(1.1, 2.5, "spread = gap", fontsize=6.3, color="0.3")
    c.set_xscale("log")
    c.set_xlim(0.01, 30)
    c.set_ylim(-0.6, 2.8)
    c.set_yticks(range(3))
    c.set_yticklabels(["28 Jul #1 event", "largest of\nother 14", "median of\nother 14"], fontsize=7)
    c.set_xlabel("Variant spread in modeled\nenhancement ÷ unexplained gap")
    c.set_title("Landfill/WWTP method choice\nmatters for 1 of 15 events", loc="left", fontsize=8)
    for ax, l in zip([am, b, c], "abc"):
        panel_letter(ax, l)
    save(fig, out, "fig6_point_sources")


if __name__ == "__main__":
    main()
