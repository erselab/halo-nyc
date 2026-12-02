"""Fig 0 - inversion procedure flowcharts.

Draws four versions:
  fig0_inversion_flowchart            streamlined five-step flow (slide size, 11 in wide)
  fig0_inversion_flowchart_poster     same flow at true poster size (~36 x 12.7 in;
                                      1 data unit = 1 inch; fonts 54/42/34/32 pt)
  fig0_inversion_flowchart_detailed   multi-column version (settings as of §32)
  fig0_inversion_flowchart_detailed_v2  same, updated for §33-34
Inputs: none (settings transcribed from halo_oe and the reference-run config.ini,
see presentations/INVERSION_METHODS.md).
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import apply_figure_style, outdir_from_args, save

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
    nO, n1, n2, n4, n5 = [node(x, Y, t, b, k, lw=1.8 if o.get("bold") else 1.1, left=o.get("left", False))
                          for x, (t, b, k, o) in zip(xs, TOP_ROW)]
    n3, nH, nP = [node(x, 8, t, b, k) for x, (t, b, k) in zip([52, 71.5, 88], BOTTOM_ROW)]
    my = Y - 1
    arr((nO["r"], my), (n1["l"], my))
    arr((n1["r"], my), (n2["l"], my), col=FIX_C)
    arr((n2["r"], my), (n4["l"], my), col=FIX_C, lw=1.6)
    arr((n4["r"], my), (n5["l"], my), col=SOL_C, lw=1.6)
    arr((n3["r"], n3["t"] - 1), (n4["l"] + 2, n4["b"]), col=OBS_C, cs="arc3,rad=0.15")
    arr((nH["cx"], nH["t"]), (nH["cx"], n4["b"]))
    arr((nP["cx"], nP["t"]), (min(nP["cx"], n4["r"] - 2), n4["b"]))
    lx, ly = 2, 9.5
    for k, lab in LEGEND:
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
        B.append(node(xl, 4.6, t, b, k))
        xl += w + bgap
    n3, nH, nP = B
    arr((n3["cx"], n3["t"]), (n4["l"] + 0.6, n4["b"]), col=OBS_C, cs="arc3,rad=-0.12")
    arr((nH["cx"], nH["t"]), (nH["cx"], n4["b"]))
    arr((nP["cx"], nP["t"]), (n4["r"] - 1.2, n4["b"]), cs="arc3,rad=0.1")
    ly = 3.9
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
    f4 = box(22, 16, 25, 10.5, "4  Per-leg background offsets",
             "25th-pct residual per leg (masked rcpts)\n→ Gaussian-process smoothing in time\n"
             "(σ 0.05 ppm, τ 600 s); fitted range\n−0.01 to +0.11 ppm", C_FIX, FIX_C)
    f5 = box(22, 6, 25, 8, "5  Enhancements", "z = XCH$_4$ − plane − leg offset", C_FIX, FIX_C, lw=1.6)
    o1 = box(49, 43, 20, 17.5, "Observation error R", V["r_err"], C_OBS, OBS_C)
    o2 = box(49, 22.5, 20, 18.5, "Receptor screening", V["screen"], C_OBS, OBS_C)
    o3 = box(49, 13.5, 20, 7, "HRRR land mask (input)", "→ footprint water fraction", C_IN, E_IN)
    s1 = box(71, 42, 21, 18.5, "Sector scale factors s$_k$(x)",
             "one field per sector, prior 1\nσ = 100% per cell\nnatural gas: 5 km correlated\n"
             "landfill, wastewater, other:\nindependent cells\n(~119k cells × 4 sectors)", C_SOL, SOL_C)
    s2 = box(71, 30, 21, 10, "Buffer super-cells φ$_j$",
             "10×10-cell blocks outside core\nprior = inventory mean ± 100%\n(nuisance; not in totals)", C_SOL, SOL_C)
    s3 = box(71, 19, 21, 9, "Per-flight offset c$_f$", "one additive constant per flight\nprior 0 ± 0.02 ppm", C_SOL, SOL_C)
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


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    streamlined(out)
    poster(out)
    detailed(out, "v1")
    detailed(out, "v2")


if __name__ == "__main__":
    main()
