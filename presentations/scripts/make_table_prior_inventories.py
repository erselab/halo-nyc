"""Prior inventory comparison table (companion to fig_prior_emission_maps).

Totals are each prior as the inversion uses it (regridded to its grid, sector grouping of
halo_oe), summed over the inversion's NYC box (40.4-41.1 N, 74.3-73.5 W) and core domain
(39.9-42.1 N, 76.9-72.5 W); t/h with Gg/yr in brackets (1 Gg/yr = 0.114 t/h).
Input: bayes_opt/figures/m6/prior_inventory_totals_th.csv (prior means from each bundle's
aggregates). Native resolutions from the source files; all three are used as time-invariant
fields. Output: table_prior_inventories.png/.pdf, prior_inventory_table.csv
"""
import matplotlib.pyplot as plt
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import FIGDATA, apply_figure_style, outdir_from_args, save

COLS = [("EPA (GEPA)", "EPA gridded\n2020"), ("EDGAR", "EDGAR\n2022"), ("M3T", "M3T\n(Pitt et al., 2024)")]
META = [("Spatial resolution", ["0.1° × 0.1°", "0.1° × 0.1°", "0.01° × 0.01° (~1 km)"]),
        ("Temporal resolution", ["monthly; annual used", "monthly; annual used", "annual"])]
SECT = [("total", "Total"), ("natural_gas", "Natural gas"), ("landfill", "Landfill"),
        ("wastewater", "Wastewater"), ("other", "Other")]
INK, GREY, BAND = "#1b1b1b", "#666666", "#f2f2f2"


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(11, 10, 9))
    t = pd.read_csv(FIGDATA / "m6/prior_inventory_totals_th.csv", header=[0, 1], index_col=0)
    gg, th = t["Gg/yr"], t["t/h"]
    rows = [("meta", lab, vals) for lab, vals in META]
    for reg, title in (("nyc_box", "NYC box emissions (t h⁻¹)"), ("core", "Core-domain emissions (t h⁻¹)")):
        rows.append(("head", title, None))
        for k, lab in SECT:
            q = f"{reg}:{k}"
            rows.append(("bold" if k == "total" else "val", lab,
                         [f"{th.loc[q, c]:.1f}  ({gg.loc[q, c]:.0f})" for c, _ in COLS]))
    pd.DataFrame([dict(row=r[1], **dict(zip([c for c, _ in COLS], r[2]))) for r in rows if r[2]]).to_csv(
        out / "prior_inventory_table.csv", index=False)
    x0, xs = 0.02, [0.36, 0.58, 0.80]
    n = len(rows)
    fig = plt.figure(figsize=(9.2, 0.36 * n + 1.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(n + 2.6, 0)
    for x, (_, lab) in zip(xs, COLS):
        ax.text(x, 0.9, lab, ha="center", va="center", fontweight="bold", fontsize=11.5, color=INK, linespacing=1.15)
    ax.plot([0.01, 0.99], [1.75, 1.75], color=INK, lw=1.2)
    y = 2.3
    for kind, lab, vals in rows:
        if kind == "head":
            y += 0.25
            ax.text(x0, y, lab, va="center", fontweight="bold", fontsize=10.5, color="#0b4f86")
            y += 1
            continue
        if kind in ("bold",):
            ax.add_patch(plt.Rectangle((0.01, y - 0.5), 0.98, 1, color=BAND, zorder=0, lw=0))
        ax.text(x0 + (0.02 if kind in ("val", "bold") else 0), y, lab, va="center",
                fontweight="bold" if kind in ("meta", "bold") else "normal", fontsize=10.5, color=INK)
        for x, v in zip(xs, vals):
            ax.text(x, y, v, ha="center", va="center", fontsize=10.5, color=INK if kind != "meta" else "#333333",
                    fontweight="bold" if kind == "bold" else "normal")
        y += 1
    ax.plot([0.01, 0.99], [y - 0.4, y - 0.4], color=INK, lw=1.0)
    ax.text(x0, y + 0.35, "Priors as used by the inversion (regridded to its grid, halo_oe sector grouping); "
            "Gg yr⁻¹ in brackets. NYC box 40.4–41.1 N, 74.3–73.5 W; core 39.9–42.1 N, 76.9–72.5 W.",
            va="top", fontsize=8.2, color=GREY, wrap=True)
    save(fig, out, "table_prior_inventories")


if __name__ == "__main__":
    main()
