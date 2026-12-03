"""How the error σ's are chosen: maximum marginal likelihood, shown as profiles.

Input: bayes_opt/figures/m6/sigma_likelihood_profiles.csv (bayes_opt/scripts/sigma_likelihood_profiles.py):
the M6 log marginal likelihood with one σ varied and the other two at their fitted values,
split into the data-fit term −½ dᵀG⁻¹d and the complexity penalty −½ log det G.
Each panel shows the change in each term from the fitted σ; their sum peaks at the fitted
value, where reduced χ² ≈ 1.
Output: fig_sigma_fit.png/.pdf
"""
import matplotlib.pyplot as plt
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import FIGDATA, apply_figure_style, outdir_from_args, panel_letter, save

LAB_M6 = {"meas": ("White measurement noise s", "independent per receptor"),
          "leg": ("Per-leg offset σ$_L$", "shared by every receptor on a leg"),
          "b": ("Model–data mismatch σ$_D$", "correlated over 40 km")}
LAB_CT = {"meas": ("White measurement noise s", "independent per receptor"),
          "time": ("Sequential error σ$_t$", "wanders in flight time"),
          "b": ("Model–data mismatch σ$_D$", "correlated over 40 km"),
          "tau": ("Correlation time τ", "of the sequential error")}
FIT, PEN, TOT, INK = "#0072B2", "#D55E00", "#1b1b1b", "#666666"


def main():
    out = outdir_from_args(__doc__)
    apply_figure_style(sizes=(10, 9, 8.5))
    ct = _common.variant() == "ct"
    LAB = LAB_CT if ct else LAB_M6
    t = pd.read_csv(FIGDATA / ("ct/sigma_likelihood_profiles_ct.csv" if ct else "m6/sigma_likelihood_profiles.csv"))
    fig, axs = plt.subplots(1, len(LAB), figsize=(4.35 * len(LAB), 4.7), sharey=False)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.64, bottom=0.15, wspace=0.32)
    for ax, (k, (title, sub)), letter in zip(axs, LAB.items(), "abcd"):
        unit = "min" if k == "tau" else "ppb"
        d = t[t.sigma == k].sort_values("value_ppb")
        o = d.loc[(d.factor - 1).abs().idxmin()]
        x = d.value_ppb
        ax.plot(x, d.fit - o.fit, color=FIT, lw=1.6, ls="--", label="data fit  −½ dᵀG⁻¹d")
        ax.plot(x, d.complexity - o.complexity, color=PEN, lw=1.6, ls=":", label="complexity  −½ log det G")
        ax.plot(x, d.loglik - o.loglik, color=TOT, lw=2.4, label="log marginal likelihood (sum)")
        ax.axvline(o.value_ppb, color=INK, lw=0.8)
        ax.plot(o.value_ppb, 0, "o", color=TOT, ms=7, zorder=5)
        ax.axhline(0, color="#cccccc", lw=0.6, zorder=0)
        ax.text(o.value_ppb, 0.97, f"  fitted {o.value_ppb:.1f} {unit}, χ² = {o.chi2:.2f}", transform=ax.get_xaxis_transform(),
                va="top", ha="left", fontsize=8.5, color=TOT, fontweight="bold")
        lo, hi = d.iloc[0], d.iloc[-1]
        ax.set_title(f"{title}\n{sub}\nχ² {lo.chi2:.2f} → {hi.chi2:.2f} across the range", loc="left", fontsize=10)
        ax.set_xlabel("τ (min)" if k == "tau" else "σ (ppb)")
        span = max(abs((d.fit - o.fit)).max(), abs((d.complexity - o.complexity)).max())
        ax.set_ylim(-1.05 * span, 1.05 * span)
        panel_letter(ax, letter, dx=-0.17, dy=1.13)
    axs[0].set_ylabel("change from the fitted σ\n(log-likelihood units)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.text(0.07, 0.955, "Each parameter of R is chosen by maximising the marginal likelihood of the data:  "
             "log p(d | σ) = −½ dᵀG⁻¹d − ½ log det G + const,   G = H Sₐ Hᵀ + R(σ)",
             fontsize=10.5, va="top")
    fig.text(0.07, 0.895, "A larger σ fits the misfit d more easily (blue rises) but spreads probability more thinly "
             "(orange falls); the best σ balances the two. One parameter varied, the others at their fitted values.",
             fontsize=9, color=INK, va="top")
    save(fig, out, "fig_sigma_fit")


if __name__ == "__main__":
    main()
