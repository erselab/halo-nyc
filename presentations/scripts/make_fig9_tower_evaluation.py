"""Fig 9 - independent evaluation against NYC in situ towers (Jul-Aug 2023; RESIDUAL_INVESTIGATION.md §37).

Inputs (bayes_opt/figures/):
  tower_evaluation/hourly.csv                    hourly tower CH4 and simulated enhancement per scenario
                                                 (footprint x posterior/prior flux; tower_evaluation.py)
  tower_evaluation/scores_background_variants.csv  afternoon scores under SNJ+HCT / combined / LDEO
                                                 backgrounds (tower_background_variants.py)
  m6/partition_m6.csv, exclude_legs/aggregate_information_inv_m3t_6flight.csv
                                                 NYC-box totals of each scenario (§34, §36)
Panels:
  (a, b) Mineola (urban) and LDEO (rural control): afternoon (16-21 UTC) daily-mean enhancement,
         measured vs simulated, both relative to the site's own lowest 10% of the previous 24 h
         (calibration-independent; same operator applied to the simulations).
  (c)    timing: correlation of measured with simulated hourly afternoon enhancement at Mineola and
         Rutgers, HALO flight days and all days, scenarios ordered by their NYC-box emissions
         (independent of the smooth background, so of the inter-network offset).
  (d)    Mineola mean afternoon enhancement under three background choices vs the simulated range:
         the absolute level depends on a 30-48 ppb offset between the rural sites.
Output: fig9_tower_evaluation.png/.pdf
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import FIGDATA, apply_figure_style, outdir_from_args, panel_letter, save

TE = FIGDATA / "tower_evaluation"
AFT = range(16, 22)
FLIGHT_DAYS = ["2023-07-26", "2023-07-28", "2023-08-05", "2023-08-09"]
BLUE, ORANGE, GREEN, INK, GREY = "#0072B2", "#E69F00", "#009E73", "#1b1b1b", "0.55"
TS = [("M3T prior", BLUE, "--", "M3T prior"), ("M3T + M6", BLUE, "-", "M3T posterior (M6)"),
      ("EDGAR + M6", ORANGE, "-", "EDGAR posterior (M6)"), ("EPA + M6", GREEN, "-", "EPA posterior (M6)")]
CORR_SCEN = ["M3T prior", "M3T reference run", "M3T + M6", "M3T + M6, α=4", "M3T + M6, α=16",
             "EDGAR + M6", "EDGAR + M6, matched core σ", "EPA + M6", "EPA + M6, matched core σ"]
CORR_LAB = {"M3T prior": "M3T prior", "M3T reference run": "M3T posterior (reference)",
            "M3T + M6": "M3T posterior (M6)", "M3T + M6, α=4": "M3T (M6), prior σ ×2",
            "M3T + M6, α=16": "M3T (M6), prior σ ×4", "EDGAR + M6": "EDGAR posterior (M6)",
            "EDGAR + M6, matched core σ": "EDGAR (M6), M3T-matched σ", "EPA + M6": "EPA posterior (M6)",
            "EPA + M6, matched core σ": "EPA (M6), M3T-matched σ"}


def ct_setup():
    """Scenario keys, labels and NYC-box values for the continuous-time (CT) error model."""
    global TS, CORR_SCEN, CORR_LAB
    TS = [("M3T prior", BLUE, "--", "M3T prior"), ("M3T + CT", BLUE, "-", "M3T posterior"),
          ("EDGAR + CT", ORANGE, "-", "EDGAR posterior"), ("EPA + CT", GREEN, "-", "EPA posterior")]
    CORR_SCEN = ["M3T prior", "M3T, no leg-scale terms", "M3T + CT", "M3T + CT, α=4", "M3T + CT, α=16",
                 "M3T + CT, prior corr. 20 km", "EDGAR + CT", "EDGAR + CT, matched core σ", "EPA + CT",
                 "EPA + CT, matched core σ"]
    CORR_LAB = {"M3T prior": "M3T prior", "M3T, no leg-scale terms": "M3T, no leg-scale error term",
                "M3T + CT": "M3T posterior", "M3T + CT, α=4": "M3T, prior σ ×2", "M3T + CT, α=16": "M3T, prior σ ×4",
                "M3T + CT, prior corr. 20 km": "M3T, prior corr. 20 km", "EDGAR + CT": "EDGAR posterior",
                "EDGAR + CT, matched core σ": "EDGAR, M3T-matched σ", "EPA + CT": "EPA posterior",
                "EPA + CT, matched core σ": "EPA, M3T-matched σ"}
    t = pd.read_csv(_common.CTDATA / "prior_sensitivity_ct.csv").drop_duplicates(subset=["group", "test"])
    v = dict(zip(t.test, t.nyc))
    a = pd.read_csv(FIGDATA / "exclude_legs/aggregate_information_inv_m3t_6flight.csv").set_index("quantity")
    nb = pd.read_csv(FIGDATA / "background_sensitivity/no_broad_terms.csv").set_index("case")
    return {"M3T prior": a.loc["nyc_box:total", "prior"], "M3T, no leg-scale terms": nb.loc["all off, L = 40 km", "nyc"],
            "M3T + CT": v["M3T"], "M3T + CT, α=4": v["α = 4"], "M3T + CT, α=16": v["α = 16"],
            "M3T + CT, prior corr. 20 km": v["all sectors 20 km"], "EDGAR + CT": v["EDGAR"],
            "EDGAR + CT, matched core σ": v["EDGAR, α = 36.5"], "EPA + CT": v["EPA (GEPA)"],
            "EPA + CT, matched core σ": v["EPA (GEPA), α = 31.7"]}


def nyc_box_values():
    if _common.variant() == "ct":
        return ct_setup()
    p = pd.read_csv(FIGDATA / "m6/partition_m6.csv")
    g = {(r.prior.split()[0], round(r.alpha, 1)): r.nyc_box for r in p.itertuples()}
    a = pd.read_csv(FIGDATA / "exclude_legs/aggregate_information_inv_m3t_6flight.csv").set_index("quantity")
    return {"M3T prior": a.loc["nyc_box:total", "prior"], "M3T reference run": a.loc["nyc_box:total", "posterior"],
            "M3T + M6": g[("M3T", 1.0)], "M3T + M6, α=4": g[("M3T", 4.0)], "M3T + M6, α=16": g[("M3T", 16.0)],
            "EDGAR + M6": g[("EDGAR", 1.0)], "EDGAR + M6, matched core σ": g[("EDGAR", 36.5)],
            "EPA + M6": g[("EPA", 1.0)], "EPA + M6, matched core σ": g[("EPA", 31.7)]}


def local_daily(h, site, cols):
    """Afternoon daily means of (value - trailing-24 h 10th percentile) for ch4 and each scenario."""
    d = h[h.site == site].set_index("time").sort_index()
    out = pd.DataFrame(index=d.index)
    for c in ["ch4"] + cols:
        out[c] = d[c] - d[c].rolling("24h", min_periods=12).quantile(0.10)
    aft = out[out.index.hour.isin(AFT)].dropna(subset=["ch4"])
    daily = aft.groupby(aft.index.floor("D")).mean()
    return daily.reindex(pd.date_range("2023-07-01", "2023-08-31", freq="D", tz="UTC")), aft


def corr(h, site, scen, days=None):
    d = h[(h.site == site) & h.time.dt.hour.isin(AFT)]
    if days is not None:
        d = d[d.time.dt.strftime("%Y-%m-%d").isin(days)]
    d = d.dropna(subset=["ch4"])
    o = d.ch4.values                    # smooth backgrounds leave the correlation unchanged
    return np.corrcoef(o, d[scen].values)[0, 1]


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(9, 8, 7))
    h = pd.read_csv(TE / "hourly.csv")
    h["time"] = pd.to_datetime(h.time, utc=True)
    nyc = nyc_box_values()
    fig = plt.figure(figsize=(11.5, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1], left=0.06, right=0.985, top=0.93, bottom=0.16,
                          hspace=0.42, wspace=0.42)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    axc, axd = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    # (a, b) time series with the site's own 24-h low background
    for ax, site, title in ((axa, "MNY", "Mineola (urban, 62 m)"), (axb, "LDEO", "LDEO (rural control, 18 m)")):
        daily, aft = local_daily(h, site, [k for k, *_ in TS])
        for dday in FLIGHT_DAYS:
            ax.axvspan(pd.Timestamp(dday, tz="UTC"), pd.Timestamp(dday, tz="UTC") + pd.Timedelta(days=1),
                       color="#b52b2c", alpha=0.10, lw=0)
        ax.plot(daily.index, daily.ch4, color=INK, lw=1.6, marker="o", ms=2.5, label="measured")
        for k, c, ls, lab in TS:
            ax.plot(daily.index, daily[k], color=c, ls=ls, lw=1.1, label=lab)
        ax.axhline(0, color=GREY, lw=0.6)
        m = aft.ch4.mean()
        sims = ", ".join(f"{aft[k].mean():.0f}" for k, *_ in TS)
        ax.set_title(f"{title}: measured {m:.0f} ppb vs simulated {sims} ppb (afternoon means)",
                     loc="left", fontsize=8)
        ax.set_ylabel("Afternoon enhancement (ppb)")
        ax.set_xlim(pd.Timestamp("2023-06-30", tz="UTC"), pd.Timestamp("2023-09-01", tz="UTC"))
    import matplotlib.dates as mdates
    for ax in (axa, axb):
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 8, 15, 22]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    axb.legend(*axa.get_legend_handles_labels(), frameon=False, fontsize=7, ncol=5, loc="upper left",
               bbox_to_anchor=(0, -0.2))
    axb.set_xlabel("2023 (shaded: HALO flight days); background = lowest 10% of the previous 24 h at each site",
                   fontsize=7.5)

    # (c) timing, ordered by NYC-box emissions (r from the §37.5 scores, SNJ+HCT background;
    #     the smooth background barely changes r)
    sv = pd.read_csv(TE / "scores_background_variants.csv")
    sv = sv[sv.background == "snj_hct"]
    order = sorted(CORR_SCEN, key=lambda k: nyc[k])
    y = np.arange(len(order))
    for site, mk, dy, col in (("MNY", "o", 0.14, BLUE), ("Rutgers", "s", -0.14, ORANGE)):
        name = "Mineola" if site == "MNY" else "Rutgers"
        for subset, filled in (("HALO flight days", True), ("all days", False)):
            t = sv[(sv.site == site) & (sv.subset == subset)].set_index("scenario").r
            axc.plot([t[k] for k in order], y + dy, mk, ms=6 if filled else 5, mew=1.2, mec=col,
                     mfc=col if filled else "white", ls="none",
                     label=f"{name}, {'flight days' if filled else 'all days'}")
    axc.set_yticks(y, [f"{CORR_LAB[k]}  ({nyc[k]:.0f})" for k in order], fontsize=7)
    axc.axvline(0, color=GREY, lw=0.6)
    axc.set_xlim(-0.2, 0.8)
    axc.set_xlabel("Correlation r, measured vs simulated (afternoon hours)")
    axc.set_title("Timing: the loosest priors (low NYC box, in brackets,\nGg yr⁻¹) lose the match at Mineola",
                  loc="left", fontsize=8)
    axc.legend(frameon=False, fontsize=6.5, ncol=1, loc="center left", bbox_to_anchor=(0.0, 0.55),
               handletextpad=0.2)

    # (d) absolute level depends on the background choice (all Jul-Aug afternoons)
    bgs = [("snj_hct", "SNJ + HCT\n(same files as Mineola)"), ("three_corr", "all three\n(dropout-corrected)"),
           ("ldeo", "LDEO\n(Commane group)")]
    sva = pd.read_csv(TE / "scores_background_variants.csv")
    t = sva[(sva.subset == "all days") & (sva.site == "MNY")]
    obs = [t[t.background == b].obs_mean.iloc[0] for b, _ in bgs]
    sim = t[t.background == "snj_hct"].set_index("scenario").mod_mean
    lo, hi = sim.loc[CORR_SCEN].min(), sim.loc[CORR_SCEN].max()
    axd.fill_between([-0.5, 2.5], lo, hi, color=BLUE, alpha=0.12, lw=0, label=f"simulated, all scenarios ({lo:.0f}–{hi:.0f})")
    axd.axhline(sim.loc["M3T prior"], color=BLUE, lw=1.0, ls="--", label=f"simulated, M3T prior ({sim.loc['M3T prior']:.0f})")
    post = "M3T + CT" if _common.variant() == "ct" else "M3T + M6"
    axd.axhline(sim.loc[post], color=BLUE, lw=1.3,
                label=f"simulated, M3T posterior{'' if _common.variant() == 'ct' else ', M6'} ({sim.loc[post]:.0f})")
    axd.plot(range(3), obs, "o", color=INK, ms=7, label="measured", zorder=5)
    for xi, o in enumerate(obs):
        axd.text(xi + 0.12, o, f"{o:.0f}", va="center", fontsize=7)
    axd.set_xticks(range(3), [l for _, l in bgs], fontsize=7)
    axd.set_xlim(-0.5, 2.5)
    axd.set_ylabel("Mineola mean afternoon\nenhancement (ppb)")
    axd.set_title("Level (all Jul–Aug afternoons): the rural sites disagree\nby 30–48 ppb, so the background choice decides",
                  loc="left", fontsize=8)
    axd.set_ylim(0, 48)
    axd.legend(frameon=False, fontsize=6.5, loc="upper left")
    for ax, l in zip((axa, axb, axc, axd), "abcd"):
        panel_letter(ax, l, dx=-0.07 if ax in (axa, axb) else -0.12)
    fig.text(0.06, 0.02, "Towers: Commane group (ASRC, LDEO, Rutgers) and SNJ/HCT/MNY files; HRRR-STILT footprints "
             "(40–42°N, 75–72.5°W). Simulated = footprint × prior or posterior emissions (steady in time). "
             "Afternoon = 16–21 UTC.", fontsize=6.5, color="0.35")
    save(fig, out, "fig9_tower_evaluation")


if __name__ == "__main__":
    main()
