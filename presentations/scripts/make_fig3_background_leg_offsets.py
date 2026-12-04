"""Fig 3 - background fitting and leg-dependent offsets.

Inputs: (a) bayes_opt/figures/footprint_land_water_fractions.csv (column bg_offset;
            legs = runs of constant offset in receptor order, 52 in total)
        (b), (c) values transcribed from RESIDUAL_INVESTIGATION.md §28.3 and §23.
        --variant m6: panel (a) shows the fixed background leg offsets plus the M6 jointly
        fitted leg offsets (bayes_opt/figures/m6/receptors_m6.csv); panels (b), (c) are the
        reference-run analyses (§28.3, §23) in both variants.
Output: fig3_background_leg_offsets[_reference].png/.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import COL, FL, SH, apply_figure_style, load_receptors, outdir_from_args, panel_letter, save

# §28.3: pooled correlation of flight-demeaned leg offset with candidate drivers (52 legs): (r, p)
REG = [("Elapsed time since takeoff", -0.299, 0.031), ("Terrain elevation under receptor", -0.306, 0.027),
       ("Clock time (UTC)", -0.120, 0.398), ("Aircraft altitude (MSL)", 0.098, 0.49),
       ("Altitude above ground", 0.107, 0.448)]
REG_LABELS = ["Elapsed time\nsince takeoff", "Terrain elevation", "Clock time (UTC)",
              "Aircraft altitude", "Height above\nground"]
# §23: single-flight residual RMS without / with 3-sigma innovation screening, receptors flagged
RMS_OFF = [0.0286, 0.0189, 0.0342, 0.0310, 0.0157, 0.0198]
RMS_ON = [0.0279, 0.0170, 0.0338, 0.0310, 0.0157, 0.0198]
N_FLAGGED = [5, 6, 3, 0, 0, 0]


def leg_offsets(d):
    legs = {}
    for f in FL:
        s = d[d.fid == f].sort_values("receptor_idx")
        seg = (s.bg_offset.diff().abs() > 1e-12).cumsum()
        legs[f] = s.groupby(seg).agg(off=("bg_offset", "first"), n=("bg_offset", "size"))
    return legs


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    rec = load_receptors()
    legs = leg_offsets(rec)
    assert sum(len(g) for g in legs.values()) == 52
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.2), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.62))
    a, b, c = axs
    ct = _common.variant() == "ct" and "t_h" in rec
    STEP = 0.2                                     # ppm between stacked flights (continuous-time panel)
    for k, f in enumerate(FL):
        if ct:      # the fitted sequential error along each flight, stacked (continuous-time model)
            r = rec[rec.fid == f].sort_values("t_h")
            off = -k * STEP
            a.axhline(off, color="0.8", lw=0.6, zorder=0)
            gap = np.r_[False, np.diff(r.t_h.values) > 2 / 60]           # break the line across turns
            y = np.where(gap, np.nan, r.seq_error.values + off)
            a.plot(r.t_h, y, "-", color=COL[f], lw=0.9)
            a.text(-0.08, off, SH[f], color=COL[f], fontsize=6.5, ha="right", va="center")
        else:
            g = legs[f]
            a.plot(np.arange(1, len(g) + 1), g.off.values, "-o", color=COL[f], ms=3, lw=1.2, label=SH[f])
    if not ct:
        a.axhline(0, color="0.6", lw=0.8, ls="--")
    if ct:
        a.set_xlabel("Hours since the flight's first receptor")
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        ybar = -STEP * 5 - 0.19
        a.plot([3.2, 3.2], [ybar, ybar + 0.1], color="#1b1b1b", lw=1.5)
        a.text(3.13, ybar + 0.05, "0.1 ppm", fontsize=6.5, va="center", ha="right")
        a.set_ylim(ybar - 0.03, 0.17)
    else:
        a.set_xticks(range(1, 11))
        a.set_xlabel("Survey leg (time order)")
    a.set_ylabel("Fitted leg background offset (ppm)")
    if not ct:
        a.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1, handlelength=1.2)
    if ct:
        a.set_ylabel("")
        a.set_title(f"Fitted error wandering in flight time:\n{rec.seq_error.min():+.2f} to "
                    f"{rec.seq_error.max():+.2f} ppm, rms {np.sqrt(np.mean(rec.seq_error ** 2)):.3f}".replace("-", "−"),
                    loc="left", fontsize=8)
    elif _common.variant() == "m6":
        allo = np.concatenate([g.off.values for g in legs.values()])
        a.set_title(f"Leg offsets, fixed + jointly fitted (M6):\n{allo.min():+.2f} to {allo.max():+.2f} ppm",
                    loc="left", fontsize=8)
    else:
        a.set_title("Fitted leg offsets range from\n−0.01 to +0.11 ppm", loc="left", fontsize=8)
    yy = np.arange(len(REG))[::-1]
    for yi, (_, r, p) in zip(yy, REG):
        sig = p < 0.05
        colr = "#1b1b1b" if sig else "0.6"
        b.plot([0, r], [yi, yi], color=colr, lw=1.2)
        b.plot(r, yi, "o", color=colr, ms=5, mfc=colr if sig else "white")
        b.text(r + (-0.03 if r < 0 else 0.03), yi + 0.28, f"p = {p:.2g}", ha="center", va="bottom",
               fontsize=6.5, color=colr)
    b.set_yticks(yy)
    b.set_yticklabels(REG_LABELS, fontsize=7)
    b.axvline(0, color="0.6", lw=0.8)
    b.set_xlim(-0.42, 0.25)
    b.set_ylim(-0.5, 4.8)
    b.set_xlabel("Pooled r with leg offset\n(52 legs, flight-demeaned)")
    b.set_title("Offsets drift with elapsed time\nand terrain, not clock time", loc="left", fontsize=8)
    for yi, f, o1, o2, k in zip(np.arange(6)[::-1], FL, RMS_OFF, RMS_ON, N_FLAGGED):
        c.plot([o1, o2], [yi, yi], color=COL[f], lw=1.2)
        c.plot(o1, yi, "o", mfc="white", mec=COL[f], ms=5, zorder=3)
        c.plot(o2, yi, "o", color=COL[f], ms=4, zorder=4)
        c.text(max(o1, o2) + 0.0015, yi, f"{k} flagged", va="center", fontsize=6.5)
    c.set_yticks(np.arange(6)[::-1])
    c.set_yticklabels([SH[f] for f in FL], fontsize=7)
    c.set_xlabel("Residual RMS (ppm)")
    c.set_xlim(0.013, 0.042)
    c.set_ylim(-0.6, 6.3)
    c.plot([], [], "o", mfc="white", mec="0.3", label="no screening")
    c.plot([], [], "o", color="0.3", ms=4, label="3σ innovation screen")
    c.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 1.04), ncol=2,
             columnspacing=0.8, handletextpad=0.3)
    c.set_title("3σ outlier screening flags points\non only 3 of 6 flights", loc="left", fontsize=8)
    for ax, l in zip(axs, "abc"):
        panel_letter(ax, l)
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.22, top=0.84)
    save(fig, out, "fig3_background_leg_offsets")


if __name__ == "__main__":
    main()
