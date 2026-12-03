"""Fig 7 - prior emissions by sector for each inventory, core domain.

Inputs: nyc_ch4_emissions.h5 (edgar, epa, pitt; umol m-2 s-1 assumed), summed as
        flux x exact cell area over the core (39.9-42.1 N, 76.9-72.5 W).
        M3T prior totals: saved flux report of runs/tune_0.03ppm_5km (constants below;
        the M3T file is not in the repo). M3T posterior = M3T prior x joint scale factors (Fig 1).
Outputs: fig7_prior_inventory_spread.png/.pdf, prior_inventory_totals_core.csv

"pitt" = Pitt, J. R., et al. (2024), Environ. Sci. Technol. 58(21), 9147-9157,
doi:10.1021/acs.est.3c10307 (NYC inventory; not Pittsburgh).
"""
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import EMISSIONS_H5, UMOL_S_TO_GG_YR, apply_figure_style, outdir_from_args, save

# halo_oe grouping keywords (first match wins; unmatched -> other). Note that 'ng_'
# also matches EDGAR aviation labels ("landing_and_takeoff", "climbing_and_descent").
KW = {"natural_gas": ["ng_", "natural gas", "fuel exploitation gas"],
      "landfill": ["landfill", "solid waste", "waste incineration", "composting", "waste burning"],
      "wastewater": ["wastewater", "waste water"]}
M3T_PRIOR_UMOL_S = {"natural_gas": 3.595e8, "landfill": 2.336e8, "wastewater": 1.452e8,
                    "other": 4.837e8, "total": 1.222e9}
POST_SF = {"natural_gas": .857, "landfill": 1.055, "wastewater": .482, "other": 1.0, "total": .907}
CATS = ["natural_gas", "landfill", "wastewater", "other", "total"]
LAB = {"natural_gas": "Natural gas", "landfill": "Landfill", "wastewater": "Wastewater",
       "other": "Other", "total": "Total"}
M3T = "m3t (from saved bundle)"
ILAB = {"edgar": "EDGAR", "epa": "EPA gridded", "pitt": "Pitt et al. (2024)", M3T: "M3T (prior used)"}
IMK = {"edgar": ("s", "#7f7f7f"), "epa": ("^", "#7f7f7f"), "pitt": ("v", "#7f7f7f"), M3T: ("o", "#1b1b1b")}
R_EARTH = 6371000.0


def group(label):
    low = label.lower()
    for g, keys in KW.items():
        if any(k in low for k in keys):
            return g
    return "other"


def inventory_totals():
    with h5py.File(EMISSIONS_H5, "r") as f:
        lat, lon = f["lat"][:], f["lon"][:]

        def edges(c):
            m = 0.5 * (c[:-1] + c[1:])
            return np.r_[c[0] - (m[0] - c[0]), m, c[-1] + (c[-1] - m[-1])]
        area = R_EARTH ** 2 * np.outer(np.abs(np.diff(np.sin(np.radians(edges(lat))))),
                                       np.abs(np.diff(np.radians(edges(lon)))))
        core = (lat[:, None] >= 39.9) & (lat[:, None] <= 42.1) & (lon[None, :] >= -76.9) & (lon[None, :] <= -72.5)
        nyc = (lat[:, None] >= 40.45) & (lat[:, None] <= 41.0) & (lon[None, :] >= -74.3) & (lon[None, :] <= -73.65)
        rows, cov, nycbox = [], {}, {}
        for inv in ["edgar", "epa", "pitt"]:
            arr = f[inv][:].astype(float)
            fill = f[inv].attrs.get("_FillValue")
            if fill is not None:
                arr = np.where(arr == float(np.asarray(fill).item()), 0, arr)
            cats = f.attrs[f"{inv}_categories"]
            labels = [s.strip() for s in (cats.decode() if isinstance(cats, bytes) else cats).split(";")]
            tot = {g: 0.0 for g in ["natural_gas", "landfill", "wastewater", "other"]}
            for i, lab in enumerate(labels):
                tot[group(lab)] += float((arr[i] * area)[core].sum())
            tot["total"] = sum(tot.values())
            tot["inventory"] = inv
            rows.append(tot)
            tt = np.clip(arr.sum(0), 0, None)
            cov[inv] = round(float((tt > 0)[core].mean()), 2)
            nycbox[inv] = float((tt * area)[nyc].sum() * UMOL_S_TO_GG_YR)
    t = pd.DataFrame(rows + [dict(inventory=M3T, **M3T_PRIOR_UMOL_S)]).set_index("inventory")
    return t * UMOL_S_TO_GG_YR, cov, nycbox


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    G, cov, nycbox = inventory_totals()
    invs = ["edgar", "epa", "pitt", M3T]
    fig, axs = plt.subplots(1, 5, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.55))
    for ax, cat in zip(axs, CATS):
        for inv in invs:
            mk, col = IMK[inv]
            ax.plot(0, G.loc[inv, cat], mk, color=col, ms=6 if inv == M3T else 5,
                    mfc=col if inv == M3T else "white", mew=1.1, label=ILAB[inv], zorder=3)
        p = G.loc[M3T, cat] * POST_SF[cat]
        ax.plot(0.35, p, "o", color="#D55E00", ms=6, zorder=4, label="M3T posterior (6-flight joint)")
        ax.annotate("", xy=(0.35, p), xytext=(0.05, G.loc[M3T, cat]),
                    arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1))
        lo, hi = G.loc[invs, cat].min(), G.loc[invs, cat].max()
        ax.set_title(f"{LAB[cat]}\n×{hi / lo:.1f} spread", loc="left", fontsize=8)
        ax.set_xlim(-0.35, 0.7)
        ax.set_xticks([])
        ax.set_ylim(0, hi * 1.18)
        ax.spines["bottom"].set_visible(False)
    axs[0].set_ylabel("Core-domain emissions (Gg CH$_4$ yr$^{-1}$)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0),
               handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Prior inventories disagree by more than the inversion adjusts M3T", x=0.07, ha="left", fontsize=9)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.78, bottom=0.15)
    save(fig, out, "fig7_prior_inventory_spread")
    G2 = G.round(1)
    G2["core_cells_with_emissions_frac"] = [cov.get(i, np.nan) for i in G2.index]
    G2["nyc_box_total"] = [round(nycbox[i], 1) if i in nycbox else np.nan for i in G2.index]
    G2.rename(index=ILAB).to_csv(out / "prior_inventory_totals_core.csv")
    print("wrote", out / "prior_inventory_totals_core.csv")


if __name__ == "__main__":
    main()
