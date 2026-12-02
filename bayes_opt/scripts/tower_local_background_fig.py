#!/usr/bin/env python3
"""Tower residuals with a per-site local background (lowest 10% of the previous 24 h).

For each surface site, background(t) = 10th percentile of that site's own hourly CH4 over
the previous 24 h (window (t-24 h, t], >= 12 valid hours). Measured enhancement = CH4 -
background. Because a trailing low percentile also removes part of a persistent urban
enhancement, the identical operator is applied to each simulated hourly series (simulated
minus its own trailing-24 h 10th percentile), so measured and simulated enhancements are
defined the same way. (A site's own background also sidesteps the inter-network offset of
§37.4.) Scenarios: M3T, EDGAR, EPA priors and their M6 posteriors (§35.2; α = 1), from
figures/tower_evaluation/hourly.csv. Scored on well-mixed afternoon hours 16-21 UTC.

Run from bayes_opt/:  python scripts/tower_local_background_fig.py
Outputs: figures/tower_evaluation/tower_local_background.png/.pdf,
         tower_local_background_scores.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tower_evaluation as TE  # noqa: E402

OUT = "figures/tower_evaluation"
SITES = ["ASRC", "MNY", "Rutgers", "LDEO", "HCT", "SNJ"]
SITE_LAB = {"ASRC": "ASRC (Manhattan, 56 m)", "MNY": "MNY Mineola (62 m)", "Rutgers": "Rutgers (20 m)",
            "LDEO": "LDEO (18 m)", "HCT": "HCT Hamden (55 m)", "SNJ": "SNJ Stockholm (53 m)"}
SCEN = [("M3T prior", "M3T", "prior"), ("M3T + M6", "M3T", "M6 posterior"),
        ("EDGAR prior", "EDGAR", "prior"), ("EDGAR + M6", "EDGAR", "M6 posterior"),
        ("EPA prior", "EPA", "prior"), ("EPA + M6", "EPA", "M6 posterior")]
COL = {"M3T": "#257de0", "EDGAR": "#f47230", "EPA": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def trailing_q10(series):
    """10th percentile over the previous 24 h (window (t-24 h, t]), >= 12 valid hours."""
    return series.rolling("24h", min_periods=12).quantile(0.10)


def main():
    h = pd.read_csv(f"{OUT}/hourly.csv")
    h["time"] = pd.to_datetime(h.time, utc=True)
    names = [s for s, _, _ in SCEN]
    rows, per_site = [], {}
    for site in SITES:
        d = h[h.site == site].set_index("time").sort_index()
        d = d[~d.index.duplicated()]
        out = pd.DataFrame(index=d.index)
        out["bg"] = trailing_q10(d.ch4)
        out["meas"] = d.ch4 - out.bg
        for k in names:
            out[f"sim:{k}"] = d[k] - trailing_q10(d[k])
            out[f"raw:{k}"] = d[k]
        aft = out[out.index.hour.isin(TE.AFTERNOON_UTC)].dropna(subset=["meas"])
        per_site[site] = aft
        for k in names:
            for kind in ("sim", "raw"):
                m, o = aft[f"{kind}:{k}"].values, aft.meas.values
                res = o - m
                rows.append(dict(site=site, scenario=k, simulated=("same 24-h low-10% background"
                                                                    if kind == "sim" else "raw footprint enhancement"),
                                 n=len(aft), meas_mean=o.mean(), sim_mean=m.mean(), resid_mean=res.mean(),
                                 resid_median=np.median(res), resid_rmse=np.sqrt(np.mean(res ** 2)),
                                 r=np.corrcoef(o, m)[0, 1] if m.std() > 0 else np.nan,
                                 slope_through_origin=(o @ m) / (m @ m) if (m @ m) > 0 else np.nan))
    sc = pd.DataFrame(rows)
    sc.to_csv(f"{OUT}/tower_local_background_scores.csv", index=False)
    pd.set_option("display.width", 250)
    t = sc[sc.simulated.str.startswith("same")]
    print("measured mean enhancement (afternoon, ppb):", t.groupby("site").meas_mean.first().round(1).to_dict())
    for q in ("sim_mean", "resid_mean", "resid_rmse", "r"):
        print(f"\n{q}:")
        print(t.pivot_table(index="scenario", columns="site", values=q, sort=False).loc[names, SITES]
              .round(2 if q == "r" else 1).to_string())

    # ---------------- figure: per site, (a) daily afternoon means over time, (b) measured vs
    # simulated (daily afternoon means), (c) hourly residual distributions per scenario
    fig, axs = plt.subplots(len(SITES), 3, figsize=(18, 3.1 * len(SITES)), constrained_layout=True,
                            gridspec_kw=dict(width_ratios=[2.3, 1, 1.5]))
    for row, site in zip(axs, SITES):
        aft = per_site[site]
        daily = aft.groupby(aft.index.floor("D")).mean(numeric_only=True)
        daily = daily.reindex(pd.date_range("2023-07-01", "2023-08-31", freq="D", tz="UTC"))   # gaps break lines
        a, b, c = row
        a.plot(daily.index, daily.meas, color=INK, lw=2, marker="o", ms=3, label="measured", zorder=5)
        for k, inv, kind in SCEN:
            a.plot(daily.index, daily[f"sim:{k}"], color=COL[inv], lw=1.3 if kind != "prior" else 1.0,
                   ls="-" if kind != "prior" else "--", alpha=0.9)
        for dday in TE.FLIGHT_DAYS:
            a.axvspan(pd.Timestamp(dday, tz="UTC"), pd.Timestamp(dday, tz="UTC") + pd.Timedelta(days=1),
                      color="#b52b2c", alpha=0.08, lw=0)
        a.axhline(0, color=INK2, lw=0.6)
        a.set_xlim(pd.Timestamp("2023-06-30", tz="UTC"), pd.Timestamp("2023-09-01", tz="UTC"))
        a.set_ylabel("enhancement (ppb)", fontsize=8)
        a.set_title(f"{SITE_LAB[site]}: afternoon (16–21 UTC) daily mean", fontsize=9, loc="left")
        lim = np.nanpercentile(np.r_[daily.meas.values, daily[[f"sim:{k}" for k in names]].values.ravel()], 99) * 1.1
        for k, inv, kind in SCEN:
            b.plot(daily[f"sim:{k}"], daily.meas, "o", ms=4, mfc=COL[inv] if kind != "prior" else "none",
                   mec=COL[inv], mew=1, alpha=0.75)
        b.plot([0, lim], [0, lim], color=INK2, lw=0.8, ls="--")
        b.set_xlim(min(0, np.nanmin(daily[[f"sim:{k}" for k in names]].values)) - 1, lim)
        b.set_ylim(min(0, np.nanmin(daily.meas)) - 1, max(lim, np.nanmax(daily.meas) * 1.05))
        b.set_xlabel("simulated (ppb)", fontsize=8); b.set_ylabel("measured (ppb)", fontsize=8)
        b.set_title("daily afternoon means; dashed = 1:1", fontsize=9, loc="left")
        data = [(aft.meas - aft[f"sim:{k}"]).values for k in names]
        bp = c.boxplot(data, vert=False, widths=0.6, showfliers=False, patch_artist=True,
                       medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2), capprops=dict(color=INK2))
        for patch, (k, inv, kind) in zip(bp["boxes"], SCEN):
            patch.set_facecolor(COL[inv] if kind != "prior" else "white"); patch.set_edgecolor(COL[inv])
            patch.set_linewidth(1.4); patch.set_alpha(0.85)
        tt = t[t.site == site].set_index("scenario")
        for i, k in enumerate(names):
            c.text(1.01, i + 1, f"mean {tt.loc[k, 'resid_mean']:+.1f}, RMSE {tt.loc[k, 'resid_rmse']:.1f}, "
                   f"r {tt.loc[k, 'r']:.2f}", transform=c.get_yaxis_transform(), fontsize=7, va="center")
        c.axvline(0, color=INK2, lw=0.8)
        c.set_yticks(range(1, len(names) + 1)); c.set_yticklabels(names, fontsize=7.5)
        c.set_xlabel("residual = measured − simulated (ppb, hourly)", fontsize=8)
        c.set_title(f"hourly residuals (n = {len(aft)}); boxes = IQR, whiskers = 1.5 IQR", fontsize=9, loc="left")
        for ax in row:
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.tick_params(labelsize=7.5); ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    handles = [Line2D([], [], color=INK, lw=2, marker="o", ms=3, label="measured")]
    for inv in COL:
        handles += [Line2D([], [], color=COL[inv], ls="--", marker="o", mfc="none", mec=COL[inv], label=f"{inv} prior"),
                    Line2D([], [], color=COL[inv], ls="-", marker="o", mfc=COL[inv], mec=COL[inv],
                           label=f"{inv} M6 posterior")]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle("Tower enhancements with a per-site local background (lowest 10% of the previous 24 h, applied "
                 "identically to measured and simulated); priors vs M6 posteriors. Shaded: HALO flight days.",
                 fontsize=10, x=0.01, ha="left")
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/tower_local_background.{ext}", dpi=130)
    print(f"\nwrote {OUT}/tower_local_background.png/.pdf, tower_local_background_scores.csv")


if __name__ == "__main__":
    main()
