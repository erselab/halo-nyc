"""Fig 0 - inversion procedure flowcharts.

Draws:
  fig0_inversion_flowchart            streamlined five-step flow (slide size, 11 in wide)
  fig0_inversion_flowchart_poster     same flow at true poster size (~36 x 12.7 in;
                                      1 data unit = 1 inch; fonts 54/42/34/32 pt)
  fig0_inversion_flowchart_detailed[_v2]  multi-column versions for the reference run (§32, §33-34);
                                      kept in DETAILED but no longer drawn (archived)
  fig0_inversion_flowchart_detailed_v3  same, for the M6 error model (§35-36) and the
                                      background ablation (BACKGROUND_ABLATION.md)
  fig0_inversion_configurations       where each term lives (fixed background, state
                                      vector, error covariance R, or absent) in each
                                      configuration, with its NYC-box result
With --variant m6 the streamlined and poster flows describe M6 (outputs get "_m6").
Inputs: settings transcribed from halo_oe and the reference-run config.ini (see
presentations/INVERSION_METHODS.md); the configuration matrix reads its results from
bayes_opt/figures/{m6,background_sensitivity,exclude_legs}/ CSVs.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import FIGDATA, apply_figure_style, outdir_from_args, save

STY = {"in": ("#F0F0F0", "#8a8a8a"), "fix": ("#FBE3B5", "#C98A00"), "obs": ("#DCEBF6", "#3d7fb0"),
       "sol": ("#BFD8EE", "#0b4f86"), "out": ("#E9DDEF", "#7d5b91")}
FIX_C, OBS_C, SOL_C = "#C98A00", "#3d7fb0", "#0b4f86"

# Box text shared by the streamlined and poster versions
TOP_ROW = [("HALO XCH$_4$", "8,078 receptors\n6 flights, 1 km", "in", {}),
           ("① Fit background", "per-flight clean-air plane\n+ one offset per survey leg\n(52 legs, smoothed in time)",
            "fix", {}),
           ("② Enhancements", "z = XCH$_4$ − background", "fix", {}),
           ("④ Bayesian inversion", "solves jointly for\n• emission scale factors\n   (4 sectors, every grid cell)\n"
            "• buffer emissions outside core\n• one offset per flight", "sol", dict(bold=True, left=True)),
           ("⑤ Results", "sector totals ± σ\nposterior flux maps\nresiduals z − Hx̂", "out", {})]
BOTTOM_ROW = [("③ Observation error R", "0.01 ppm measurement\n+ 0.025 ppm model mismatch\n(correlated over 1.5 km)",
               "obs"),
              ("Jacobians H", "STILT–HRRR\ncolumn footprints", "in"),
              ("Prior emissions", "M3T inventory\n4 sectors", "in")]
LEGEND = [("fix", "fitted first, then held fixed"), ("sol", "fitted jointly in the inversion")]
HEADING = "HALO–NYC CH$_4$ flux inversion"

# M6 versions (--variant m6): leg offsets and a 40 km mismatch in R (§35.2); the pre-fitted
# leg offsets and the per-flight offset are redundant once the leg term is in R (ablation)
TOP_ROW_M6 = [TOP_ROW[0],
              ("① Fit background", "per-flight clean-air plane\n+ pre-fitted leg offsets\n(redundant with ③; optional)",
               "fix", {}),
              TOP_ROW[2],
              ("④ Bayesian inversion", "solves jointly for\n• emission scale factors\n   (4 sectors, every grid cell)\n"
               "• buffer emissions outside core\n• one offset per flight\n   (redundant with ③; optional)", "sol", dict(bold=True, left=True)),
              TOP_ROW[4]]
BOTTOM_ROW_M6 = [("③ Observation error R", "4.5 ppb measurement\n+ one offset per survey leg\n   (52 legs, 13–25 ppb)\n"
                  "+ 26 ppb mismatch\n   (correlated over 40 km)", "obs"),
                 BOTTOM_ROW[1], BOTTOM_ROW[2]]
LEGEND_M6 = LEGEND + [("obs", "error covariance, σ's fitted by likelihood")]

# Continuous-time (CT) versions (default --variant ct): the best-fitting model (§38.4) --
# plane-only background, no per-flight offset, R = white + exponential-in-time + 40 km mismatch
TOP_ROW_CT = [TOP_ROW[0],
              ("① Fit background", "per-flight clean-air plane\n(lower envelope of receptors\nleast sensitive to the city)",
               "fix", {}),
              TOP_ROW[2],
              ("④ Bayesian inversion", "solves jointly for\n• emission scale factors\n   (4 sectors, every grid cell)\n"
               "• buffer emissions outside core", "sol", dict(bold=True, left=True)),
              TOP_ROW[4]]
BOTTOM_ROW_CT = [("③ Observation error R", "2.5 ppb measurement\n+ 38 ppb error wandering\n   in flight time (τ ≈ 9 min)\n"
                  "+ 14 ppb mismatch\n   (correlated over 40 km)", "obs"),
                 BOTTOM_ROW[1], BOTTOM_ROW[2]]


def rows():
    """Box text for the current --variant."""
    if _common.variant() == "m6":
        return TOP_ROW_M6, BOTTOM_ROW_M6, LEGEND_M6
    if _common.variant() == "ct":
        return TOP_ROW_CT, BOTTOM_ROW_CT, LEGEND_M6
    return TOP_ROW, BOTTOM_ROW, LEGEND


def streamlined(out):
    fig = plt.figure(figsize=(11, 3.7))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 37)
    ax.axis("off")
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    def node(x, y, title, body, kind, lw=1.1, left=False):
        fc, ec = STY[kind]
        t1 = ax.text(x, y, title, ha="center", va="bottom", fontsize=9, fontweight="bold", color="#1b1b1b", zorder=3)
        fig.canvas.draw()
        b1 = inv.transform(t1.get_window_extent(r))
        t2 = ax.text(b1[0, 0] if left else x, y - 0.6, body, ha="left" if left else "center", va="top",
                     fontsize=7.8, color="#2b2b2b", linespacing=1.35, zorder=3)
        fig.canvas.draw()
        bb = [inv.transform(t.get_window_extent(r)) for t in (t1, t2)]
        x0, x1 = min(b[0, 0] for b in bb) - 1.6, max(b[1, 0] for b in bb) + 1.6
        y0, y1 = min(b[0, 1] for b in bb) - 1.3, max(b[1, 1] for b in bb) + 1.1
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=lw, zorder=2))
        return dict(l=x0, r=x1, b=y0, t=y1, cx=(x0 + x1) / 2, cy=(y0 + y1) / 2)

    def arr(p, q, col="#555555", lw=1.3, cs="arc3,rad=0"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=col, lw=lw,
                                     connectionstyle=cs, shrinkA=2, shrinkB=2, zorder=1))
    Y = 27
    xs = [8, 31, 53.5, 77, 102]
    top, bottom, legend = rows()
    nO, n1, n2, n4, n5 = [node(x, Y, t, b, k, lw=1.8 if o.get("bold") else 1.1, left=o.get("left", False))
                          for x, (t, b, k, o) in zip(xs, top)]
    n3, nH, nP = [node(x, 8 if _common.variant() == "reference" else 9.5, t, b, k)
                  for x, (t, b, k) in zip([52, 71.5, 88], bottom)]
    my = Y - 1
    arr((nO["r"], my), (n1["l"], my))
    arr((n1["r"], my), (n2["l"], my), col=FIX_C)
    arr((n2["r"], my), (n4["l"], my), col=FIX_C, lw=1.6)
    arr((n4["r"], my), (n5["l"], my), col=SOL_C, lw=1.6)
    arr((n3["r"], n3["t"] - 1), (n4["l"] + 2, n4["b"]), col=OBS_C, cs="arc3,rad=0.15")
    arr((nH["cx"], nH["t"]), (nH["cx"], n4["b"]))
    arr((nP["cx"], nP["t"]), (min(nP["cx"], n4["r"] - 2), n4["b"]))
    lx, ly = 2, 9.5
    for k, lab in legend:
        fc, ec = STY[k]
        ax.add_patch(FancyBboxPatch((lx, ly - 1), 3.2, 2.2, boxstyle="round,pad=0,rounding_size=0.5", fc=fc, ec=ec, lw=1))
        ax.text(lx + 4.2, ly + 0.1, lab, va="center", fontsize=7.8)
        ly -= 3.6
    ax.text(2, 35, HEADING, fontsize=10.5, fontweight="bold", va="center")
    save(fig, out, "fig0_inversion_flowchart")
    plt.close(fig)


def poster(out):
    FS = dict(head=54, title=42, body=34, leg=32)      # points at printed size
    LW = dict(box=4, boxbold=7, arrow=5)
    W_IN, H_IN = 36, 13.5
    fig = plt.figure(figsize=(W_IN, H_IN))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_IN)
    ax.set_ylim(0, H_IN)                                # data units = inches
    ax.axis("off")
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    PADX, PADT, PADB, GAPT = 0.45, 0.35, 0.4, 0.15

    def measure(title, body):
        t1 = ax.text(0, 0, title, ha="left", va="bottom", fontsize=FS["title"], fontweight="bold")
        t2 = ax.text(0, 0, body, ha="left", va="top", fontsize=FS["body"], linespacing=1.3)
        fig.canvas.draw()
        b1, b2 = inv.transform(t1.get_window_extent(r)), inv.transform(t2.get_window_extent(r))
        t1.remove()
        t2.remove()
        return b1[1, 0] - b1[0, 0], b1[1, 1] - b1[0, 1], b2[1, 0] - b2[0, 0], b2[1, 1] - b2[0, 1]

    def node(xl, ytop, title, body, kind, bold=False, left=False):
        w1, h1, w2, h2 = measure(title, body)
        w = max(w1, w2) + 2 * PADX
        h = PADT + h1 + GAPT + h2 + PADB
        fc, ec = STY[kind]
        ax.add_patch(FancyBboxPatch((xl, ytop - h), w, h, boxstyle="round,pad=0,rounding_size=0.25", fc=fc, ec=ec,
                                    lw=LW["boxbold" if bold else "box"], zorder=2))
        cx = xl + w / 2
        ax.text(cx, ytop - PADT - h1, title, ha="center", va="bottom", fontsize=FS["title"], fontweight="bold",
                color="#1b1b1b", zorder=3)
        if left:
            ax.text(xl + PADX + (w - 2 * PADX - max(w1, w2)) / 2, ytop - PADT - h1 - GAPT, body, ha="left", va="top",
                    fontsize=FS["body"], color="#2b2b2b", linespacing=1.3, zorder=3)
        else:
            ax.text(cx, ytop - PADT - h1 - GAPT, body, ha="center", va="top", fontsize=FS["body"], color="#2b2b2b",
                    linespacing=1.3, zorder=3)
        return dict(l=xl, r=xl + w, t=ytop, b=ytop - h, cx=cx, cy=ytop - h / 2, w=w)

    def arr(p, q, col="#555555", cs="arc3,rad=0"):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=48, color=col, lw=LW["arrow"],
                                     connectionstyle=cs, shrinkA=6, shrinkB=6, zorder=1))
    TOP_ROW, BOTTOM_ROW, LEGEND = rows()
    ws = [max(a[0], a[2]) + 2 * PADX for a in (measure(t, b) for t, b, _, _ in TOP_ROW)]
    margin = 0.5
    gap = (W_IN - 2 * margin - sum(ws)) / 4
    TOP, xl, N = 11.6, margin, []
    for (t, b, k, o), w in zip(TOP_ROW, ws):
        N.append(node(xl, TOP, t, b, k, **o))
        xl += w + gap
    nO, n1, n2, n4, n5 = N
    ay = TOP - 1.05
    for a_, b_, c_ in [(nO, n1, "#555555"), (n1, n2, FIX_C), (n2, n4, FIX_C), (n4, n5, SOL_C)]:
        arr((a_["r"], ay), (b_["l"], ay), col=c_)
    bw = [max(a[0], a[2]) + 2 * PADX for a in (measure(t, b) for t, b, _ in BOTTOM_ROW)]
    bgap = 0.7
    total = sum(bw) + 2 * bgap
    xl = min(n4["cx"] - total / 2, W_IN - margin - total)
    B = []
    for (t, b, k), w in zip(BOTTOM_ROW, bw):
        B.append(node(xl, 4.6 if _common.variant() == "reference" else 5.9, t, b, k))
        xl += w + bgap
    n3, nH, nP = B
    arr((n3["cx"], n3["t"]), (n4["l"] + 0.6, n4["b"]), col=OBS_C, cs="arc3,rad=-0.12")
    arr((nH["cx"], nH["t"]), (nH["cx"], n4["b"]))
    arr((nP["cx"], nP["t"]), (n4["r"] - 1.2, n4["b"]), cs="arc3,rad=0.1")
    ly = 3.9 if _common.variant() == "reference" else 4.4
    for k, lab in LEGEND:
        fc, ec = STY[k]
        ax.add_patch(FancyBboxPatch((margin, ly - 0.3), 0.9, 0.6, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=LW["box"]))
        ax.text(margin + 1.2, ly, lab, va="center", fontsize=FS["leg"])
        ly -= 1.0
    ax.text(margin, 12.85, HEADING, fontsize=FS["head"], fontweight="bold", va="center")
    fig.set_size_inches(36, 12.7)
    ax.set_ylim(0.8, 13.5)                              # crop empty bottom; keeps 1 unit = 1 inch
    save(fig, out, "fig0_inversion_flowchart_poster")
    plt.close(fig)


DETAILED = {
    "v1": dict(
        prior="M3T (13 fields) grouped\ninto 4 sectors:\nnatural gas, landfill,\nwastewater, other\n\n"
              "alternatives (not yet\ninverted): EDGAR, EPA,\nPitt et al. (2024)",
        r_err="measurement 0.01 ppm (indep.)\n+ model–data mismatch\n0.025 ppm, correlated\nalong-track over 1.5 km\n"
              "(2.25 km tested)\nblock-diagonal by flight",
        screen="structural (before solve):\n• water fraction > 20%\n   (§32 experiment; off)\n• leg-edge footprint\n"
               "   discontinuity (off)\nresidual-based (after):\n• 3σ innovation outliers\n   (off in reference run)",
        name="fig0_inversion_flowchart_detailed"),
    "v2": dict(
        prior="M3T (13 fields) grouped\ninto 4 sectors:\nnatural gas, landfill,\nwastewater, other\n\n"
              "alternatives also inverted\n(§33.2): EDGAR, EPA;\nsame residuals, total\nfollows the prior",
        r_err="measurement 0.01 ppm (indep.)\n+ model–data mismatch\n0.025 ppm, correlated\nalong-track over 1.5 km\n"
              "(0.75–40 km tested, §34.5)\nblock-diagonal by flight",
        screen="structural (before solve):\n• water fraction > 20%\n   (§32 experiment; off)\n• leg-edge footprint\n"
               "   discontinuity (off)\n• drop whole legs (§33.5; off)\nresidual-based (after):\n"
               "• 3σ innovation outliers\n   (off in reference run)",
        name="fig0_inversion_flowchart_detailed_v2"),
    "v3": dict(
        prior="M3T (13 fields) grouped\ninto 4 sectors:\nnatural gas, landfill,\nwastewater, other\n\n"
              "alternatives also inverted\n(§33.2): EDGAR, EPA;\nsame residuals, total\nfollows the prior",
        r_err="M6 (§35.2; σ's by likelihood):\nmeasurement 4.5 ppb (indep.)\n+ per-leg offsets σ$_L$B Bᵀ\n"
              "   (52 legs; 13 ppb, 25 ppb\n   without the c$_f$ and pre-fit\n   leg offsets)\n"
              "+ mismatch 26 ppb, spherical,\n   40 km, within each flight",
        screen="structural (before solve):\n• water fraction > 20%\n   (§32 experiment; off)\n• leg-edge footprint\n"
               "   discontinuity (off)\n• drop whole legs (§33.5; off)\nheavy tails (§36.1):\n"
               "• Student-t on white part\n   (NYC box ±2; not needed)",
        f4_title="4  Per-leg offsets (optional)",
        f4="25th-pct residual per leg (masked rcpts)\n→ GP smoothing in time (σ 0.05 ppm,\n"
           "τ 600 s). Redundant with the leg term\nin R: NYC box 84.5 with, 86.0 without",
        f5="z = XCH$_4$ − plane (− leg offset)",
        s3_title="Per-flight offset c$_f$ (optional)",
        s3="one additive constant per flight\nprior 0 ± 0.02 ppm; redundant with\nthe leg term in R (−16 log L)",
        name="fig0_inversion_flowchart_detailed_v3"),
}


def detailed(out, version):
    V = DETAILED[version]
    C_IN, C_FIX, C_OBS, C_SOL, C_OUT = "#EEEEEE", "#FBE3B5", "#D6E9F5", "#BFD8EE", "#E9DDEF"
    E_IN, E_OUT = "#8a8a8a", "#7d5b91"
    fig = plt.figure(figsize=(11, 6.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 110)
    ax.set_ylim(-3.5, 66)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, lw=1.0):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=lw))
        ax.text(x + 0.8, y + h - 0.8, title, fontsize=7.8, fontweight="bold", va="top", ha="left", color="#1b1b1b")
        ax.text(x + 0.8, y + h - 3.1, body, fontsize=7.2, va="top", ha="left", color="#2b2b2b", linespacing=1.25)
        return (x, y, w, h)

    def lane(x, w, title, col):
        ax.text(x + w / 2, 63.6, title, ha="center", va="center", fontsize=8.6, fontweight="bold", color=col)
        ax.plot([x + 0.5, x + w - 0.5], [62.3, 62.3], color=col, lw=1.6)

    def poly(pts, col="#555555", lw=1.1):
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=col, lw=lw, solid_capstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=9, color=col, lw=lw,
                                     shrinkA=0, shrinkB=1))
    R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)    # noqa: E731
    Lp = lambda b: (b[0], b[1] + b[3] / 2)          # noqa: E731
    T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])    # noqa: E731
    B = lambda b: (b[0] + b[2] / 2, b[1])           # noqa: E731
    lane(1, 19, "Inputs", "#555555")
    lane(22, 25, "Fitted before the solve, then held fixed", FIX_C)
    lane(49, 20, "Observation model", OBS_C)
    lane(71, 21, "Solved jointly (state vector)", SOL_C)
    lane(94, 15.5, "Outputs", E_OUT)
    i2 = box(1, 51, 19, 9.5, "Column Jacobians H", "STILT driven by HRRR\nppm per µmol m$^{-2}$ s$^{-1}$\ncore + buffer cells",
             C_IN, E_IN)
    i1 = box(1, 39, 19, 10, "HALO column XCH$_4$", "1 km along-track receptors\n6 flights, 26 Jul–9 Aug 2023\n8,078 receptors",
             C_IN, E_IN)
    i4 = box(1, 28.5, 19, 8.5, "Raw flight files", "elapsed time per receptor\n(Jacobians carry none)", C_IN, E_IN)
    i3 = box(1, 6, 19, 20.5, "Prior emissions E$_k$", V["prior"], C_IN, E_IN)
    f1 = box(22, 51, 25, 9.5, "1  Domain sensitivity → fit mask",
             's$_i$ = Σ$_{\\rm core}$ H$_{ij}$ ; keep the 50% of\nreceptors least sensitive to the core\n'
             '("clean air" for background fits)', C_FIX, FIX_C)
    f2 = box(22, 39, 25, 10, "2  Per-flight background plane",
             "b$_i$ = a + b·lat + c·lon, fitted to the\nlower envelope (25th pct, 5 iterations)\n"
             "of masked receptors; evaluated at all", C_FIX, FIX_C)
    f3 = box(22, 28.5, 25, 8.5, "3  Leg detection", "time gap > 8 s + NE/SW heading reversal;\nshort legs merged → 52 legs",
             C_FIX, FIX_C)
    f4 = box(22, 16, 25, 10.5, V.get("f4_title", "4  Per-leg background offsets"),
             V.get("f4", "25th-pct residual per leg (masked rcpts)\n→ Gaussian-process smoothing in time\n"
                         "(σ 0.05 ppm, τ 600 s); fitted range\n−0.01 to +0.11 ppm"), C_FIX, FIX_C)
    f5 = box(22, 6, 25, 8, "5  Enhancements", V.get("f5", "z = XCH$_4$ − plane − leg offset"), C_FIX, FIX_C, lw=1.6)
    o1 = box(49, 43, 20, 17.5, "Observation error R", V["r_err"], C_OBS, OBS_C)
    o2 = box(49, 22.5, 20, 18.5, "Receptor screening", V["screen"], C_OBS, OBS_C)
    o3 = box(49, 13.5, 20, 7, "HRRR land mask (input)", "→ footprint water fraction", C_IN, E_IN)
    s1 = box(71, 42, 21, 18.5, "Sector scale factors s$_k$(x)",
             "one field per sector, prior 1\nσ = 100% per cell\nnatural gas: 5 km correlated\n"
             "landfill, wastewater, other:\nindependent cells\n(~119k cells × 4 sectors)", C_SOL, SOL_C)
    s2 = box(71, 30, 21, 10, "Buffer super-cells φ$_j$",
             "10×10-cell blocks outside core\nprior = inventory mean ± 100%\n(nuisance; not in totals)", C_SOL, SOL_C)
    s3 = box(71, 19, 21, 9, V.get("s3_title", "Per-flight offset c$_f$"),
             V.get("s3", "one additive constant per flight\nprior 0 ± 0.02 ppm"), C_SOL, SOL_C)
    s4 = box(71, 4, 21, 13, "Bayesian solve",
             "x̂ = x$_a$ + S$_a$Hᵀ(HS$_a$Hᵀ+R)$^{-1}$(z − Hx$_a$)\nobservation-space solution;\n"
             "flights share one flux state", C_SOL, SOL_C, lw=1.6)
    u1 = box(94, 47, 15.5, 13.5, "Sector totals ± σ", "A x̂, A Ŝ Aᵀ over core\n(µmol s$^{-1}$ → Gg yr$^{-1}$)", C_OUT, E_OUT)
    u2 = box(94, 33, 15.5, 12, "Posterior maps", "scale factors and\nflux perturbations\n(s − 1)·E$_k$", C_OUT, E_OUT)
    u3 = box(94, 18, 15.5, 13, "Residuals z − Hx̂", "per receptor, per leg;\nreduced χ², DOFS", C_OUT, E_OUT)
    u4 = box(94, 4, 15.5, 12, "Diagnostics & tests",
             "sensitivity tests in\nTable 1 (background,\nerror model, transport,\nprior, point sources)", C_OUT, E_OUT)
    for src in (i2, i1, i4):
        poly([R(src), (22, R(src)[1])])
    for a_, b_ in [(f1, f2), (f2, f3), (f3, f4), (f4, f5)]:
        poly([B(a_), T(b_)], col=FIX_C)
    poly([R(f5), (71, 10)], col=FIX_C, lw=1.5)
    poly([B(i3), (10.5, -1.8), (81.5, -1.8), (81.5, 4)])
    ax.text(46, -1.2, "prior means E$_k$ (sector fields and buffer means)", fontsize=6.5, color="#555555", ha="center")
    poly([T(o3), B(o2)])
    poly([B(o1), T(o2)], col=OBS_C)
    poly([R(o2), (70, R(o2)[1]), (70, 13), (71, 13)], col=OBS_C)
    for a_, b_ in [(s1, s2), (s2, s3), (s3, s4)]:
        poly([B(a_), T(b_)], col=SOL_C)
    ax.plot([92, 93.2, 93.2], [10.5, 10.5, 53.75], color=SOL_C, lw=1.1)
    for u in (u1, u2, u3):
        poly([(93.2, Lp(u)[1]), Lp(u)], col=SOL_C)
    poly([B(u3), T(u4)], col=E_OUT)
    save(fig, out, V["name"])
    plt.close(fig)


def config_results():
    """NYC box, its SD and the fit for each configuration, from the analysis CSVs."""
    import numpy as np
    import pandas as pd
    BS = FIGDATA / "background_sensitivity"
    pm = pd.read_csv(FIGDATA / "m6/priors_m6.csv").iloc[0]
    agg = pd.read_csv(FIGDATA / "exclude_legs/aggregate_information_inv_m3t_6flight.csv").set_index("quantity")
    nb = pd.read_csv(BS / "no_broad_terms.csv").set_index("case")
    base = nb.loc["M6, plane-only b (refit)", "loglik"]
    res = {"ref": dict(nyc=agg.loc["nyc_box:total", "posterior"], sd=agg.loc["nyc_box:total", "posterior_sd"],
                       fit=f"{pm.loglik_ref - pm.loglik_m6:+,.0f}".replace("-", "−")),
           "m6": dict(nyc=pm["mean:nyc_box:total"], sd=pm["sd:nyc_box:total"], fit="0"),
           "simple": dict(nyc=nb.loc["only leg term kept (c_f = 0)", "nyc"], sd=nb.loc["only leg term kept (c_f = 0)", "nyc_sd"],
                          fit=f"{nb.loc['only leg term kept (c_f = 0)', 'loglik'] - base:+,.0f} †".replace("-", "−")),
           "none": dict(nyc=nb.loc["all off, L = 40 km", "nyc"], sd=nb.loc["all off, L = 40 km", "nyc_sd"],
                        fit=f"{nb.loc['all off, L = 40 km', 'loglik'] - base:+,.0f} †".replace("-", "−"))}
    sig = {"simple": nb.loc["only leg term kept (c_f = 0)"], "none": nb.loc["all off, L = 40 km"],
           "m6": nb.loc["M6 control"]}
    tc = BS / "leg_time_correlation.csv"
    if tc.exists():
        t = pd.read_csv(tc)
        bst = t.loc[t.loglik.idxmax()]
        res["time"] = dict(nyc=bst.nyc, sd=bst.nyc_sd, fit=f"{bst.loglik - base:+,.0f} †".replace("-", "−"))
        sig["time"] = bst
    rc = BS / "receptor_time_correlation.csv"
    if rc.exists():                       # continuous-in-time error (§38.4), same data as the † cases
        r = pd.read_csv(rc).set_index("case").loc["time only, τ fitted"]
        res["cont"] = dict(nyc=r.nyc, sd=r.nyc_sd, fit=f"{r.loglik - base:+,.0f} †".replace("-", "−"))
        sig["cont"] = pd.Series(dict(meas_ppb=r.meas, mdm_ppb=r.b, time_ppb=r.time, tau_min=r.tau_min))
    return res, sig


def configurations(out):
    """Matrix: where each term lives in each configuration, and what it gives."""
    import numpy as np
    res, sig = config_results()
    ct = _common.variant() == "ct" and "cont" in res
    rec = "cont" if ct else "m6"
    cols = [("ref", "Reference\nrun"), ("m6", "M6" if ct else "M6\n(recommended)"), ("simple", "M6, simplified")]
    if "time" in res:
        cols.append(("time", "M6 simplified,\ntime-correlated legs"))
    if "cont" in res:
        cols.append(("cont", "Continuous-time error\n(recommended)" if ct else "M6 simplified,\ncontinuous-time error"))
    cols.append(("none", "No leg-scale\nterms"))
    p = lambda c, k: sig[c][k] if c in sig else np.nan                       # noqa: E731
    leg_txt = {"ref": None, "m6": ("R", f"{p('m6', 'leg_ppb'):.0f} ppb, independent"),
               "simple": ("R", f"{p('simple', 'leg_ppb'):.0f} ppb, independent"), "none": None}
    if "time" in res:
        t = sig["time"]
        leg_txt["time"] = ("R", f"{t.drift_ppb:.0f} ppb drift, τ {t.tau_min:.0f} min"
                                + (f"\n+ {t.jump_ppb:.0f} ppb jumps" if t.jump_ppb > 0.5 else ""))
    if "cont" in res:
        leg_txt["cont"] = ("R", f"continuous in time:\n{sig['cont'].time_ppb:.0f} ppb, τ {sig['cont'].tau_min:.0f} min")
    rows_ = [
        ("Lower-envelope plane", "background b", {c: ("fix", "per flight") for c, _ in cols}),
        ("Pre-fitted leg offsets", "background b",
         {c: ("fix", "GP in time") if c in ("ref", "m6") else None for c, _ in cols}),
        ("Emission scale factors + buffer", "state x", {c: ("sol", "4 sectors × cells") for c, _ in cols}),
        ("Per-flight offset c$_f$", "state x", {c: ("sol", "σ 20 ppb") if c in ("ref", "m6") else None for c, _ in cols}),
        ("White measurement noise", "R",
         {c: ("obs", "10 ppb" if c == "ref" else f"{p(c, 'meas_ppb'):.1f} ppb") for c, _ in cols}),
        ("Leg-scale / sequential error", "R", {c: (("obs", leg_txt[c][1]) if leg_txt.get(c) else None) for c, _ in cols}),
        ("Correlated mismatch", "R",
         {c: ("obs", "25 ppb, 1.5 km" if c == "ref" else f"{p(c, 'mdm_ppb'):.0f} ppb, 40 km") for c, _ in cols}),
    ]
    STY_C = {"fix": STY["fix"], "sol": STY["sol"], "obs": STY["obs"]}
    nC, nR = len(cols), len(rows_)
    W0, CW, RH, HH = 4.2, 2.35, 0.62, 0.95
    fig = plt.figure(figsize=(W0 + nC * CW + 0.3, HH + (nR + 2.4) * RH + 1.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W0 + nC * CW + 0.3)
    ax.set_ylim(-(nR + 2.4) * RH - 1.2, HH + 0.1)
    ax.axis("off")
    for j, (c, lab) in enumerate(cols):
        x = W0 + j * CW + CW / 2
        ax.text(x, HH / 2, lab, ha="center", va="center", fontsize=8.6, fontweight="bold",
                color=SOL_C if c == rec else "#1b1b1b")
    ax.plot([0.1, W0 + nC * CW + 0.2], [0, 0], color="#1b1b1b", lw=1)
    for i, (name, where, cells) in enumerate(rows_):
        y = -(i + 0.5) * RH
        ax.text(0.15, y + 0.09, name, va="center", fontsize=8.2, fontweight="bold")
        ax.text(0.15, y - 0.17, where, va="center", fontsize=7, color="#666666")
        for j, (c, _) in enumerate(cols):
            x0 = W0 + j * CW
            v = cells.get(c)
            if v is None:
                ax.text(x0 + CW / 2, y, "—", ha="center", va="center", fontsize=9, color="#9a9a9a")
                continue
            fc, ec = STY_C[v[0]]
            ax.add_patch(FancyBboxPatch((x0 + 0.08, y - RH / 2 + 0.06), CW - 0.16, RH - 0.12,
                                        boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=ec, lw=0.8))
            ax.text(x0 + CW / 2, y, v[1], ha="center", va="center", fontsize=7.2, linespacing=1.1)
        ax.plot([0.1, W0 + nC * CW + 0.2], [y - RH / 2, y - RH / 2], color="#e3e3e3", lw=0.5, zorder=0)
    yb = -(nR + 0.2) * RH
    ax.plot([0.1, W0 + nC * CW + 0.2], [yb, yb], color="#1b1b1b", lw=1)
    for k, (lab, f) in enumerate([("NYC box (Gg yr$^{-1}$)",
                                   lambda r: f"{r['nyc']:.1f}" + ("" if np.isnan(r["sd"]) else f" ± {r['sd']:.1f}")),
                                  ("Fit: Δ log L vs M6", lambda r: r["fit"])]):
        y = yb - (k + 0.6) * RH
        ax.text(0.15, y, lab, va="center", fontsize=8.2, fontweight="bold")
        for j, (c, _) in enumerate(cols):
            r = res[c]
            hi = c == "none"
            ax.text(W0 + j * CW + CW / 2, y, f(r), ha="center", va="center", fontsize=8.2,
                    color="#b5651d" if hi else ("#0b4f86" if c == rec else "#1b1b1b"),
                    fontweight="bold" if k == 0 else "normal")
    yl = yb - 2.35 * RH
    xl = 0.15
    for k, lab in [("fix", "fixed before the solve"), ("sol", "state vector (solved)"),
                   ("obs", "error covariance R (σ's by likelihood)")]:
        fc, ec = STY[k]
        ax.add_patch(FancyBboxPatch((xl, yl - 0.13), 0.42, 0.26, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=0.8))
        ax.text(xl + 0.55, yl, lab, va="center", fontsize=7.4)
        xl += 3.3
    ax.text(0.15, yl - 0.5, "† compared with M6 refitted on the same plane-only background. Putting a term in the state or in R "
            "gives the same flux posterior; R lets its σ be fitted. NYC-box prior (M3T): 149 Gg yr$^{-1}$.",
            fontsize=6.6, color="#555555", va="top")
    save(fig, out, "fig0_inversion_configurations")
    plt.close(fig)


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    if _common.variant() in ("m6", "ct"):  # poster set
        poster(out)
        configurations(out)
    else:                                   # reference-run versions (archived)
        streamlined(out)
        poster(out)
        for v in ("v1", "v2", "v3"):
            detailed(out, v)


if __name__ == "__main__":
    main()
