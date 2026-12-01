#!/usr/bin/env python3
"""How well are regional / category totals constrained, and by which legs? (§34.3)

Thin driver over :class:`halo_oe.posthoc.FactorSolver` -- no re-solve. For a
total T = aᵀx: prior variance aᵀSa a, posterior variance aᵀSa a − uᵀG⁻¹u
(u = Wᵀa), posterior shift Σ_i k_i d_i (k = G⁻¹u, so k_i d_i is receptor i's
exact additive contribution, summed by leg), and an exact leave-one-leg-out.

Validation printed: posterior means vs. the saved solve, posterior sd of the
core total vs. report.json, and (for the control) removing the |z|>5 legs
reproduces the z5 re-run's totals.

Run from bayes_opt/:
  python scripts/aggregate_information.py runs/inv_m3t_6flight [runs/m3t_exlegs_z5_6flight ...]
Outputs (figures/exclude_legs/): aggregate_information_<bundle>.csv,
  leg_influence_<bundle>.csv, leg_influence_<bundle>.png
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver, CONV_GG_PER_YR  # noqa: E402

OUT = "figures/exclude_legs"
CONTROL = "runs/inv_m3t_6flight"
Z5_LEGS = {"20230726_1": [0, 2], "20230728_1": [0, 4, 6], "20230728_2": [0, 1], "20230809": [9]}
CONV = CONV_GG_PER_YR
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
C_POS, C_NEG = "#b52b2c", "#1757ac"


def analyse(run):
    S = FactorSolver(run)
    name = S.view.name
    ag = S.aggregates()
    sol = S.solve(aggregates=ag)
    names = ag["names"]
    tab = pd.DataFrame(dict(quantity=names, prior=ag["prior_mean"], posterior=sol.mean,
                            prior_sd=np.sqrt(ag["prior_var"]), posterior_sd=sol.sd))
    tab["variance_reduction"] = 1 - tab.posterior_sd ** 2 / tab.prior_sd ** 2
    tab["shift_in_prior_sd"] = (tab.posterior - tab.prior) / tab.prior_sd
    rep = S.view.report
    t = tab.set_index("quantity")
    print(f"\n=== {name}: n_obs {S.n}")
    print(f"check: re-solved vs saved posterior mean of totals, max |diff| "
          f"{np.abs(sol.mean - ag['post_mean']).max():.2e} Gg/yr")
    print(f"check: core total posterior sd {t.loc['core:total', 'posterior_sd']:.2f} vs report.json "
          f"{rep['posterior_stddev'][-1] * CONV:.2f}; mean {t.loc['core:total', 'posterior']:.2f} "
          f"vs {rep['posterior'][-1] * CONV:.2f}")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tab.to_csv(f"{OUT}/aggregate_information_{name}.csv", index=False)

    rows = S.leg_influence(ag, sol)
    legtab = pd.DataFrame([dict(flight=r["flight"], leg=r["leg"], n=r["n"],
                                **{f"contrib:{q}": v for q, v in zip(names, r["contrib"])},
                                **{f"loo_change:{q}": v for q, v in zip(names, r["loo_change"])})
                           for r in rows])
    legtab.to_csv(f"{OUT}/leg_influence_{name}.csv", index=False)
    return S, ag, name, legtab


def concentration(x):
    """fewest legs whose |contribution| covers 50% / 80% of Σ|contribution|."""
    a = np.sort(np.abs(x))[::-1]; c = np.cumsum(a) / a.sum()
    return int(np.searchsorted(c, 0.5) + 1), int(np.searchsorted(c, 0.8) + 1)


def report_legs(name, legtab):
    print(f"\n--- {name}: which legs move each total (additive shift contributions, Gg/yr)")
    for q in ["nyc_box:total", "nyc_box:natural_gas", "core:total", "core:natural_gas",
              "core:landfill", "core:wastewater", "core:other"]:
        c = legtab[f"contrib:{q}"].values
        n50, n80 = concentration(c)
        top = legtab.assign(c=c).reindex(np.argsort(-np.abs(c)))[:5]
        tops = ", ".join(f"{r.flight}:{r.leg} {r.c:+.1f}" for r in top.itertuples())
        loo = legtab[f"loo_change:{q}"].values
        j = np.argmax(np.abs(loo))
        print(f"  {q:20s} shift {c.sum():+7.1f} | {n50} legs give 50%, {n80} give 80% of Σ|contrib| "
              f"| top: {tops} | largest LOO change {loo[j]:+.1f} ({legtab.flight[j]}:{legtab.leg[j]})")


def plot_legs(name, legtab, qs=("nyc_box:total", "core:natural_gas", "core:total")):
    fig, axs = plt.subplots(len(qs), 1, figsize=(15, 3.4 * len(qs)), constrained_layout=True, sharex=True)
    lab = [f"{f[4:]}:{l}" for f, l in zip(legtab.flight, legtab.leg)]
    x = np.arange(len(lab))
    z5 = np.array([l in Z5_LEGS.get(f, []) for f, l in zip(legtab.flight, legtab.leg)])
    for ax, q in zip(axs, qs):
        c = legtab[f"contrib:{q}"].values
        loo = legtab[f"loo_change:{q}"].values
        ax.bar(x, c, width=0.7, color=np.where(c >= 0, C_POS, C_NEG), label="contribution to posterior − prior")
        ax.plot(x, -loo, "o", ms=5, mfc="white", mec=INK, mew=1.2, label="− (change when leg is left out)")
        for xi in x[z5]:
            ax.axvspan(xi - 0.45, xi + 0.45, color="#f47230", alpha=0.15, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{q}: shift {c.sum():+.1f} Gg/yr (shaded = |z|>5 leg)", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("Gg CH₄/yr", fontsize=8, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    fl = legtab.flight.values
    for ax in axs:
        for xi in np.flatnonzero(fl[1:] != fl[:-1]):
            ax.axvline(xi + 0.5, color=INK2, lw=0.6, ls=":")
    axs[0].legend(fontsize=8, frameon=False, loc="upper right")
    axs[-1].set_xticks(x); axs[-1].set_xticklabels(lab, rotation=90)
    axs[-1].set_xlabel("flight (MMDD_n):leg", fontsize=8, color=INK2)
    fig.savefig(f"{OUT}/leg_influence_{name}.png", dpi=140)
    plt.close(fig)


def main():
    runs = sys.argv[1:] or [CONTROL]
    for run in runs:
        S, ag, name, legtab = analyse(run)
        report_legs(name, legtab)
        plot_legs(name, legtab)
        if os.path.abspath(run) == os.path.abspath(CONTROL):
            drop = S.leg_mask(Z5_LEGS)
            pred = S.solve(keep=~drop, aggregates=ag).mean
            zf = f"{OUT}/aggregate_information_m3t_exlegs_z5_6flight.csv"
            z5 = pd.read_csv(zf).set_index("quantity") if os.path.exists(zf) else None
            print(f"\nvalidation: control factors with the 8 |z|>5 legs removed ({drop.sum()} receptors)")
            for q, p in zip(ag["names"], pred):
                ref = "" if z5 is None else f"  z5 run {z5.loc[q, 'posterior']:.2f}"
                print(f"  {q:20s} predicted {p:8.2f}{ref}")


if __name__ == "__main__":
    main()
