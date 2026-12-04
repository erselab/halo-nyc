"""Conclusions figure: NYC-box CH4 emissions by sector, prior vs HALO posterior, with the
EDGAR and EPA inventories marked.

Input: bayes_opt/figures/ct/prior_sensitivity_ct.csv (bayes_opt/scripts/export_ct_results.py priors):
NYC-box (40.4-41.1 N, 74.3-73.5 W) sector totals for the M3T prior and its posterior under the
best-fitting error model (continuous error in flight time), and the EDGAR and EPA priors as the
inversion uses them. Gg CH4 yr^-1; the t h^-1 axis on top uses 1 Gg yr^-1 = 0.114 t h^-1.
Output: fig_conclusions.png/.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import apply_figure_style, outdir_from_args, save

SECT = [("natural_gas", "Natural gas"), ("wastewater", "Wastewater"), ("landfill", "Landfill"), ("other", "Other")]
BLUE, GREY, ORANGE, GREEN, INK = "#0072B2", "0.35", "#E69F00", "#009E73", "#1b1b1b"
TH = 1000 / 8760


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(11, 10, 9.5))
    c = pd.read_csv(_common.CTDATA / "prior_sensitivity_ct.csv").drop_duplicates(subset=["group", "test"]).set_index("test")
    m, ed, ep = c.loc["M3T"], c.loc["EDGAR"], c.loc["EPA (GEPA)"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[2.3, 1], wspace=0.08))
    fig.subplots_adjust(left=0.13, right=0.985, top=0.80, bottom=0.27)

    def row(ax, y, key, label_values=True):
        p, q, s = m[f"prior:nyc_box:{key}"], m[f"mean:nyc_box:{key}"], m[f"sd:nyc_box:{key}"]
        ax.annotate("", xy=(q, y), xytext=(p, y), arrowprops=dict(arrowstyle="->", color="0.6", lw=1.2,
                                                                  shrinkA=6, shrinkB=6), zorder=1)
        ax.plot(p, y, "o", mfc="white", mec=GREY, mew=1.8, ms=10, zorder=3)
        ax.errorbar(q, y, xerr=s, fmt="o", color=BLUE, ms=10, capsize=4, lw=2, zorder=4)
        ax.plot(ed[f"prior:nyc_box:{key}"], y + 0.22, "s", color=ORANGE, ms=7, zorder=2)
        ax.plot(ep[f"prior:nyc_box:{key}"], y + 0.22, "^", color=GREEN, ms=8, zorder=2)
        if label_values:
            if abs(p - q) < 12:          # prior and posterior too close for separate labels
                txt = (f"{q:.0f}, unchanged (no information)" if abs(p - q) < 0.5
                       else f"{q:.0f} ± {s:.0f}  (prior {p:.0f})")
                ax.text(max(p, q + s) + 3.5, y, txt, ha="left", va="center", fontsize=9.5, color=BLUE)
            else:
                ax.text(q, y - 0.33, f"{q:.0f} ± {s:.0f}", ha="center", va="top", fontsize=9.5, color=BLUE)
                ax.text(p, y - 0.33, f"{p:.0f}", ha="center", va="top", fontsize=9.5, color=GREY)

    ys = np.arange(len(SECT))[::-1]
    for y, (k, _) in zip(ys, SECT):
        row(a, y, k)
    a.set_yticks(ys, [lab for _, lab in SECT])
    a.set_ylim(-0.75, len(SECT) - 0.4)
    a.set_xlim(-2, 88)
    a.set_xlabel("NYC-box CH$_4$ emissions (Gg yr$^{-1}$)")
    a.set_title("By sector", loc="left")
    row(b, 0, "total")
    b.set_yticks([0], ["Total"])
    b.set_ylim(-0.55, 0.45)
    b.set_xlim(50, 160)
    b.set_xlabel("Gg yr$^{-1}$")
    b.set_title("NYC-box total", loc="left")
    b.yaxis.tick_right()
    for ax in (a, b):
        sec = ax.secondary_xaxis("top", functions=(lambda x: x * TH, lambda x: x / TH))
        sec.set_xlabel("t h$^{-1}$", fontsize=9)
        ax.grid(axis="x", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
    h = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=GREY, mew=1.8, ms=9, label="M3T prior"),
         plt.Line2D([], [], marker="o", ls="none", color=BLUE, ms=9, label="HALO posterior ± 1σ"),
         plt.Line2D([], [], marker="s", ls="none", color=ORANGE, ms=7, label="EDGAR (2022)"),
         plt.Line2D([], [], marker="^", ls="none", color=GREEN, ms=8, label="EPA gridded (2020)")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.suptitle(f"HALO lowers NYC-area CH$_4$ from {m['prior:nyc_box:total']:.0f} to {m['mean:nyc_box:total']:.0f} "
                 f"± {m['sd:nyc_box:total']:.0f} Gg yr$^{{-1}}$, mostly wastewater; posterior wastewater matches EDGAR "
                 "and EPA", x=0.02, ha="left", fontsize=11.5, y=0.985)
    save(fig, out, "fig_conclusions")


if __name__ == "__main__":
    main()
