"""Fig 4 - transport sensitivity tests.

Inputs: none read from disk. Values transcribed from RESIDUAL_INVESTIGATION.md
(§15, §18, §20, §30.3; section next to each constant).
Output: fig4_transport_sensitivity.png/.pdf
"""
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import COL, FL, SH, apply_figure_style, outdir_from_args, panel_letter, save

# §15: summed log-likelihood over 15 plume events vs obs-error correlation length (rel. 1.5 km)
L_KM = [1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
DLL = [0, 7.0, 11.8, 15.4, 20.4, 23.6, 25.8, 28.6, 30.1]
ROTATION_GAIN = 0.15   # §18: best gain from rotating footprints +-30 deg
# §20 phase 1: along-track half-max decay length of footprint similarity (km)
DECAY = {"20230726_1": 7.9, "20230728_1": 8.6, "20230728_2": 10.0, "20230805": 12.1,
         "20230726_2": 12.9, "20230809": 19.6}
# §30.3: HRRR - HALO lidar boundary-layer height, receptor-mean bias (m)
PBL_BIAS = {"20230726_1": -34, "20230726_2": -102, "20230728_1": 45, "20230728_2": -121,
            "20230805": -167, "20230809": 318}
# §20 phase 2: modeled - observed autocorrelation gap (lags <= 30 s); whole flight / plume receptors
GAP_ALL = {"20230805": .172, "20230809": .019, "20230726_1": -.148, "20230726_2": .173,
           "20230728_1": -.169, "20230728_2": -.016}
GAP_PLUME = {"20230805": .399, "20230809": .406, "20230726_1": -.150, "20230726_2": -.008,
             "20230728_1": -.207, "20230728_2": 0.0}


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 5.4), gridspec_kw=dict(wspace=0.45, hspace=0.75))
    (a, b), (c, e) = axs
    a.plot(L_KM, DLL, "-o", color="#1b1b1b", ms=4, label="Observation-error correlation length")
    a.axhspan(0, ROTATION_GAIN, color="#E69F00", alpha=0.5, lw=0)
    a.text(10, 1.6, f"Footprint rotation ±30°: best gain +{ROTATION_GAIN}", ha="right", fontsize=7,
           color="#9a6400")
    a.text(10, 9, "Prior correlation length\n0–3 km: likelihood unchanged", ha="right", fontsize=7, color="0.4")
    a.set_xlabel("Observation-error correlation length (km)")
    a.set_ylabel("Δ log-likelihood vs 1.5 km")
    a.set_title("Transport error behaves like correlated\nobservation error, not a wind-rotation bias",
                loc="left", fontsize=8)
    a.set_ylim(-2, 33)
    yy = np.arange(6)[::-1]
    for yi, f in zip(yy, FL):
        b.plot([0, DECAY[f]], [yi, yi], color=COL[f], lw=1.2)
        b.plot(DECAY[f], yi, "o", color=COL[f], ms=5)
        b.text(DECAY[f] + 0.6, yi, f"{DECAY[f]:.1f}", va="center", fontsize=6.5)
    b.set_yticks(yy)
    b.set_yticklabels([SH[f] for f in FL], fontsize=7)
    b.set_xlim(0, 23)
    b.set_xlabel("Along-track footprint similarity\nhalf-max decay length (km)")
    b.set_title("9 Aug footprints are the broadest\n(19.6 km vs 7.9–12.9 km)", loc="left", fontsize=8)
    for yi, f in zip(yy, FL):
        v = PBL_BIAS[f]
        c.plot([0, v], [yi, yi], color=COL[f], lw=1.2)
        c.plot(v, yi, "o", color=COL[f], ms=5)
        c.text(v + (14 if v > 0 else -14), yi, f"{v:+d}", va="center", ha="left" if v > 0 else "right",
               fontsize=6.5)
    c.axvline(0, color="0.6", lw=0.8)
    c.set_xlim(-260, 400)
    c.set_yticks(yy)
    c.set_yticklabels([SH[f] for f in FL], fontsize=7)
    c.set_xlabel("HRRR − HALO lidar boundary-layer height (m)\n(receptor-mean bias)")
    c.set_title("HRRR mixing layer shallower than lidar on\n4 flights, 318 m deeper on 9 Aug",
                loc="left", fontsize=8)
    for yi, f in zip(yy, FL):
        e.annotate("", xy=(GAP_PLUME[f], yi), xytext=(GAP_ALL[f], yi),
                   arrowprops=dict(arrowstyle="->", color=COL[f], lw=1.2, shrinkA=3, shrinkB=3))
        e.plot(GAP_ALL[f], yi, "o", mfc="white", mec=COL[f], ms=5)
        e.plot(GAP_PLUME[f], yi, "o", color=COL[f], ms=5)
    e.axvline(0, color="0.6", lw=0.8)
    e.set_xlim(-0.3, 0.5)
    e.set_yticks(yy)
    e.set_yticklabels([SH[f] for f in FL], fontsize=7)
    e.set_xlabel("Autocorrelation gap, modeled − observed\n(lags ≤ 30 s)")
    e.plot([], [], "o", mfc="white", mec="0.3", label="whole flight")
    e.plot([], [], "o", color="0.3", label="plume receptors only")
    e.legend(frameon=False, fontsize=6.5, loc="upper right", bbox_to_anchor=(1.03, 1.02))
    e.set_title("Modeled plumes too smooth along-track\non 5 Aug and 9 Aug", loc="left", fontsize=8)
    for ax, l in zip([a, b, c, e], "abcd"):
        panel_letter(ax, l)
    fig.subplots_adjust(left=0.1, right=0.98, bottom=0.12, top=0.92)
    save(fig, out, "fig4_transport_sensitivity")


if __name__ == "__main__":
    main()
