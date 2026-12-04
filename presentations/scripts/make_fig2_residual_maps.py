"""Fig 2 - posterior residual maps for the six flights on a Natural Earth basemap.

Input:  bayes_opt/figures/footprint_land_water_fractions.csv (column post_resid)
        Natural Earth 1:10m layers (downloaded by cartopy on first use).
        --variant m6: M6 posterior residuals (bayes_opt/figures/m6/receptors_m6.csv).
Output: fig2_residual_maps[_reference].png/.pdf
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import (FL, SH, STATUS, apply_figure_style, draw_basemap, load_receptors,
                     ne_layers, outdir_from_args, projections, save)

EXT = [-75.25, -72.2, 40.22, 41.62]
CLIP = (-75.85, 39.65, -71.6, 42.25)   # layer clip box (extent padded by ~0.5 deg)
VLIM = 0.06                            # colour scale clipped at +-0.06 ppm (~98% of receptors)


def main():
    out = outdir_from_args(__doc__)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    apply_figure_style(sizes=(9, 8, 7))
    d = load_receptors()
    ct = _common.variant() == "ct"
    if ct:
        # Whitened innovations w = G^(-1/2) d: under a correct model independent N(0, 1), so any
        # remaining structure is what the whole model (prior + error covariance) fails to explain.
        import pandas as pd
        d["post_resid"] = d.w
        st = pd.read_csv(_common.CTDATA / "whitened_stats.csv")
        st = st[st.model == "continuous-time error"].set_index("flight")
        stm6 = pd.read_csv(_common.CTDATA / "whitened_stats.csv")
        stm6 = stm6[stm6.model == "M6"].set_index("flight")
    vlim = 3.0 if ct else VLIM
    pc, proj = projections()
    layers = ne_layers(CLIP)
    fig = plt.figure(figsize=(7.4, 4.0))
    gs = fig.add_gridspec(2, 3, left=0.02, right=0.86, wspace=0.04, hspace=0.2, bottom=0.05, top=0.88)
    axs = []
    for i, f in enumerate(FL):
        ax = fig.add_subplot(gs[i // 3, i % 3], projection=proj)
        draw_basemap(ax, layers, EXT, pc, gridlines=([-75, -74, -73], [40.5, 41, 41.5]))
        axs.append(ax)
        s = d[d.fid == f]
        sc = ax.scatter(s.lon, s.lat, c=s.post_resid, s=2.2, cmap="RdBu_r", vmin=-vlim, vmax=vlim,
                        lw=0, transform=pc, rasterized=True, zorder=3)
        rms = np.sqrt(np.mean(s.post_resid ** 2))
        ax.set_title(SH[f], loc="left")
        lab = (f"var {st.loc[f, 'var']:.2f}, lag-1 {st.loc[f, 'lag1']:+.2f}, kurt. {st.loc[f, 'kurtosis']:+.1f}"
               f"\n|w| > 3: {st.loc[f, 'frac_gt3']:.1%}" if ct else
               f"RMS {rms:.3f} ppm, n = {len(s):,}\nstatus: {STATUS[f]}")
        ax.text(0.02, 0.97, lab,
                transform=ax.transAxes, va="top", fontsize=6.5,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.2), zorder=6)
    axs[0].text(-74.05, 40.83, "NYC", transform=pc, fontsize=6.5, ha="right", va="bottom", zorder=6,
                color="#333333")
    cax = fig.add_axes([0.88, 0.17, 0.016, 0.6])
    cb = fig.colorbar(sc, cax=cax, extend="both")
    cb.set_label("Whitened innovation w (σ units)" if ct else "Posterior residual z − Hx̂ (ppm XCH$_4$)", fontsize=8)
    if ct:
        a, m = st.loc["all"], stm6.loc["all"]
        fig.suptitle("Whitened innovations w = G$^{-1/2}$d (continuous-time error model): independent N(0, 1) if the "
                     f"model is right.\nAll flights: variance {a['var']:.2f}, along-track lag-1 {a['lag1']:+.2f}, "
                     f"excess kurtosis {a['kurtosis']:+.1f} (M6: {m['var']:.2f}, {m['lag1']:+.2f}, {m['kurtosis']:+.1f})",
                     x=0.02, ha="left", fontsize=8.5)
    else:
      fig.suptitle("Residuals remain spatially organized (banded or broad gradients) after the "
                 "six-flight joint inversion" + {"m6": " (M6 error model)", "ct": " (continuous-time error model;\nleg mean of the fitted sequential error removed)"}.get(_common.variant(), ""),
                 x=0.02, ha="left", fontsize=9)
    fig.text(0.02, 0.008, "Gridlines every 1° longitude, 0.5° latitude. Star: Manhattan. "
             "Basemap: Natural Earth 1:10m.", fontsize=6.5, color="0.35")
    save(fig, out, "fig2_residual_maps")


if __name__ == "__main__":
    main()
