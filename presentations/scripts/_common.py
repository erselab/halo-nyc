"""Shared settings and helpers for the halo-nyc presentation figure scripts.

Paths
-----
REPO    : repository root. Defaults to two levels above this file
          (presentations/scripts/ -> repo); override with HALO_NYC_ROOT.
FIGDATA : bayes_opt/figures (CSV inputs written by the analysis scripts).
PRES    : presentations/ (tables/CSVs that some scripts read).

Every script takes --outdir (default: presentations/scripts/output) so that a
run never overwrites the committed figures in presentations/.
"""
import argparse
import os
from pathlib import Path

REPO = Path(os.environ.get("HALO_NYC_ROOT", Path(__file__).resolve().parents[2]))
FIGDATA = REPO / "bayes_opt" / "figures"
PRES = REPO / "presentations"
EMISSIONS_H5 = REPO / "nyc_ch4_emissions.h5"
DEFAULT_OUT = Path(__file__).resolve().parent / "output"

# Flight order, labels and Okabe-Ito colours (identical in every figure)
FL = ["20230726_1", "20230726_2", "20230728_1", "20230728_2", "20230805", "20230809"]
SH = {"20230726_1": "26 Jul (flight 1)", "20230726_2": "26 Jul (flight 2)",
      "20230728_1": "28 Jul (flight 1)", "20230728_2": "28 Jul (flight 2)",
      "20230805": "5 Aug", "20230809": "9 Aug"}
COL = dict(zip(FL, ["#0072B2", "#56B4E9", "#E69F00", "#D55E00", "#CC79A7", "#009E73"]))
# Per-flight status from RESIDUAL_INVESTIGATION.md "Current status"
STATUS = {"20230726_1": "partial", "20230726_2": "explained", "20230728_1": "open",
          "20230728_2": "open", "20230805": "open", "20230809": "explained"}

# Reference-run receptor table (runs/legtest_legoffset_6flight export)
RECEPTOR_CSV = FIGDATA / "footprint_land_water_fractions.csv"

# Conversion: 1 umol/s CH4 -> Gg/yr  (1e-6 * 16.043 g/mol * 3.1536e7 s / 1e9)
UMOL_S_TO_GG_YR = 5.0593e-7


# Which inversion the result-dependent figures show (set by --variant):
#   "ct"        -- default: the best-fitting error model, a continuous error in flight
#                  time (white + exponential-in-time + 40 km mismatch; plane-only
#                  background, no per-flight offset; §38.4), from bayes_opt/figures/ct/
#                  (bayes_opt/scripts/export_ct_results.py). Outputs carry no suffix.
#   "m6"        -- the M6 model (measurement + per-leg offsets + 40 km mismatch, §35.2),
#                  from bayes_opt/figures/m6/. Outputs get "_m6" (archived in archive/m6/).
#   "reference" -- the original reference run (1.5 km mismatch). Outputs get "_reference".
VARIANT = "ct"
M6DATA = FIGDATA / "m6"
CTDATA = FIGDATA / "ct"


def outdir_from_args(description):
    global VARIANT
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--outdir", default=str(DEFAULT_OUT),
                   help="output folder (default: presentations/scripts/output)")
    p.add_argument("--variant", choices=["ct", "m6", "reference"], default="ct",
                   help="inversion shown in result-dependent figures (default: ct)")
    a = p.parse_args()
    VARIANT = a.variant
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    return out


def variant():
    return VARIANT


def apply_figure_style(*, frame="open", font=None, sizes=(8, 7, 6), grid=False):
    """rcParams used for every figure: size ladder (base, secondary, tick),
    outward ticks, open frame, frameless legends, 300-dpi tight save,
    TrueType (Type 42) fonts embedded in PDFs."""
    import matplotlib as mpl
    base, secondary, tick = sizes
    boxed = frame == "boxed"
    rc = {
        "font.family": "sans-serif", "font.size": base,
        "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": secondary,
        "xtick.labelsize": tick, "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": boxed, "axes.spines.right": boxed,
        "axes.spines.left": frame != "none", "axes.spines.bottom": frame != "none",
        "axes.grid": bool(grid), "legend.frameon": False,
        "figure.dpi": 200, "savefig.dpi": 300, "savefig.bbox": "tight",
        "axes.titleweight": "normal", "axes.titlelocation": "left",
        "axes.labelweight": "normal", "lines.linewidth": 1.2,
        "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
    }
    if font:
        rc["font.sans-serif"] = [font, "DejaVu Sans"]
    mpl.rcParams.update(rc)


def panel_letter(ax, letter, dx=-0.18, dy=1.02, fontsize=None):
    """Bold lower-case panel letter outside the top-left corner of ax."""
    import matplotlib.pyplot as plt
    if fontsize is None:
        fontsize = plt.rcParams.get("font.size", 8) + 1
    ax.text(dx, dy, letter.lower(), transform=ax.transAxes,
            fontweight="bold", fontsize=fontsize, va="bottom", ha="left")


def save(fig, out, name, **kw):
    """Write name.png (300 dpi) and name.pdf (vector) to out ("_m6" / "_reference" appended for those variants)."""
    if VARIANT != "ct":
        name = f"{name}_{VARIANT}"
    fig.savefig(out / f"{name}.png", dpi=300, **kw)
    fig.savefig(out / f"{name}.pdf", **kw)
    print("wrote", out / f"{name}.png", "and .pdf")


def load_receptors():
    """Reference receptor table, or its M6 version (post_resid / bg_offset under M6;
    reference values kept as post_resid_ref / bg_offset_ref) for --variant m6."""
    import pandas as pd
    if VARIANT == "ct":
        return pd.read_csv(CTDATA / "receptors_ct.csv")
    return pd.read_csv(M6DATA / "receptors_m6.csv" if VARIANT == "m6" else RECEPTOR_CSV)


# ---------------------------------------------------------------- basemaps
# Natural Earth 1:10m layers via cartopy. cartopy downloads them on first use
# into its data_dir (set NATURAL_EARTH_DIR to use or populate a local copy).
LAND = "#ecebe6"
WATER = "#dbe7f0"
MANHATTAN = (-73.97, 40.78)


def _cartopy():
    import cartopy
    if os.environ.get("NATURAL_EARTH_DIR"):
        cartopy.config["data_dir"] = os.environ["NATURAL_EARTH_DIR"]
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shp
    return ccrs, shp


def projections():
    ccrs, _ = _cartopy()
    pc = ccrs.PlateCarree()
    proj = ccrs.LambertConformal(central_longitude=-73.7, central_latitude=40.9,
                                 standard_parallels=(40, 42))
    return pc, proj


def ne_layers(clip_bounds):
    """Natural Earth land/ocean/coastline/state lines clipped to
    clip_bounds = (lon0, lat0, lon1, lat1)."""
    from shapely.geometry import box
    _, shp = _cartopy()
    clip = box(*clip_bounds)

    def geoms(cat, name):
        r = shp.Reader(shp.natural_earth("10m", cat, name))
        # skip null records (some Natural Earth caches / pyshp versions return None)
        return [g.intersection(clip) for g in r.geometries() if g is not None and g.intersects(clip)]
    return {"land": geoms("physical", "land"), "ocean": geoms("physical", "ocean"),
            "coast": geoms("physical", "coastline"),
            "states": geoms("cultural", "admin_1_states_provinces_lines")}


def draw_basemap(ax, layers, extent, pc, gridlines=(None, None), star=True):
    ax.set_extent(extent, crs=pc)
    ax.add_geometries(layers["land"], pc, facecolor=LAND, edgecolor="none", zorder=0)
    ax.add_geometries(layers["ocean"], pc, facecolor=WATER, edgecolor="none", zorder=0.1)
    ax.add_geometries(layers["coast"], pc, facecolor="none", edgecolor="#8f8f8f", lw=0.4, zorder=0.2)
    ax.add_geometries(layers["states"], pc, facecolor="none", edgecolor="#a0a0a0", lw=0.5,
                      ls=(0, (3, 2)), zorder=0.2)
    if star:
        ax.plot(*MANHATTAN, marker="*", ms=6, color="#333333", transform=pc, zorder=5,
                mec="white", mew=0.4)
    xl, yl = gridlines
    if xl is not None:
        ax.gridlines(draw_labels=False, lw=0.3, color="0.6", alpha=0.5, xlocs=xl, ylocs=yl)
