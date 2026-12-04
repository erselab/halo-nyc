#!/usr/bin/env python3
"""Export everything the poster needs under the continuous-time (CT) error model.

CT (RESIDUAL_INVESTIGATION.md §38.4; M6_ERROR_MODEL.md §3) is the best-fitting error model:
background = lower-envelope plane per flight (no pre-fitted leg offsets), no per-flight
offset in the state, and
    R = s² I + σ_t² K_t + σ_D² C₄₀,   K_t[i, j] = exp(−|t_i − t_j| / τ) within a flight,
with s, σ_t, σ_D, τ fitted on the M3T control ("time only, τ fitted" in
figures/background_sensitivity/receptor_time_correlation.csv) and held fixed for the other
priors, as M6's σ's were. All results are exact re-solves from saved factors.

Parts (all by default; or name them):
  receptors  figures/ct/receptors_ct.csv: CT posterior residual per receptor, the fitted
             sequential error e = σ_t² K_t G⁻¹ d, and its leg mean (Figs 2, 3)
  priors     figures/ct/prior_sensitivity_ct.csv: the Fig 8 rows under CT (inventories,
             prior correlation length, α on core emissions, M3T-matched EDGAR/EPA σ)
  profiles   figures/ct/sigma_likelihood_profiles_ct.csv: log-likelihood profiles of
             s, σ_t, σ_D and τ (fig_sigma_fit)
  tower      CT posterior flux maps appended to evaluation/tower_scenarios.npz (Fig 9)
  whiten     whitened innovations G^(-1/2) d for CT and M6 (Fig 2) and their statistics

Run from bayes_opt/:  python scripts/export_ct_results.py [receptors priors profiles tower]
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from m6_factor_followups import emission_split, FLIGHT_DATA_DIR, CONTROL  # noqa: E402
from background_sensitivity import build_background, CTRL, SENS  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "figures/ct"
BS = "figures/background_sensitivity"
CT = pd.read_csv(f"{BS}/receptor_time_correlation.csv").set_index("case").loc["time only, τ fitted"]
P = dict(meas=CT.meas * 1e-3, time=CT.time * 1e-3, b=CT.b * 1e-3, tau=CT.tau_min)     # ppm, ppm, ppm, min
BUNDLES = {"M3T": CONTROL, "EDGAR": "runs/inv_edgar_6flight", "EPA (GEPA)": "runs/inv_epa_6flight",
           "all sectors 5 km": "runs/m3t_corr5km_6flight", "all sectors 20 km": "runs/m3t_corr20km_6flight",
           "natural gas 20 km only": "runs/m3t_corr_ng20_6flight",
           "landfill, wastewater, other 20 km": "runs/m3t_corr_rest20_6flight"}
ALPHAS = [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 4.0, 16.0]
MATCHED = {"EDGAR": 36.5, "EPA (GEPA)": 31.7}


class Setup:
    """One bundle under CT: data vector with the plane-only background, no per-flight offset."""

    def __init__(self, path):
        self.S = S = FactorSolver(path); v = S.view; r = v.receptors
        self.ag = S.aggregates(); self.names = list(self.ag["names"])
        self.core, other = emission_split(S)
        u = S.used
        self.fl = fl = v.flight[u]
        self.same = fl[:, None] == fl[None, :]
        self.other = other - v.cfg.get_float("offset", "stddev") ** 2 * self.same
        ids, t = v.legs(FLIGHT_DATA_DIR)
        self.ids, self.tu = ids[u], t[u]
        z = np.load(SENS); sens = {k: z[k] for k in z.files}
        b, *_ = build_background(v, sens, r["receptor_lat"], r["receptor_lon"], r["receptor_obs"], ids, t,
                                 **{**CTRL, "legs": False})
        self.d = (r["receptor_obs"] - b - r["prior_modeled"])[u]
        self.C40 = S.mdm_correlation(40.0)
        self.dt = np.abs(self.tu[:, None] - self.tu[None, :])

    def Kt(self, tau_min):
        return np.exp(-self.dt / (tau_min * 60.0)) * self.same

    def R(self, p=P):
        return p["meas"] ** 2 * np.eye(self.S.n) + p["time"] ** 2 * self.Kt(p["tau"]) + p["b"] ** 2 * self.C40

    def solve(self, alpha=1.0, p=P, R=None):
        R = self.R(p) if R is None else R
        cf = cho_factor(alpha * self.core + self.other + R, lower=True, check_finite=False)
        Gd = cho_solve(cf, self.d, check_finite=False)
        U = alpha * self.ag["U"]
        K = cho_solve(cf, U, check_finite=False)
        mean = self.ag["prior_mean"] + U.T @ Gd
        sd = np.sqrt(np.clip(alpha * self.ag["prior_var"] - np.einsum("ij,ij->j", U, K), 0, None))
        q = float(self.d @ Gd)
        ll = -0.5 * (q + 2 * np.log(np.diag(cf[0])).sum() + self.d.size * np.log(2 * np.pi))
        return dict(mean=mean, sd=sd, Gd=Gd, R=R, loglik=ll, chi2=q / self.d.size)

    def tot(self, x, name):
        return x[self.names.index(name)]


def part_receptors():
    s = Setup(CONTROL)
    sol = s.solve()
    resid = sol["R"] @ sol["Gd"]
    e = P["time"] ** 2 * (s.Kt(P["tau"]) @ sol["Gd"])
    d = pd.read_csv("figures/m6/receptors_m6.csv")            # bundle order (flight, receptor index)
    assert len(d) == s.S.n
    key = s.fl * 1000 + s.ids
    legmean = pd.Series(e).groupby(key).transform("mean").values
    d["post_resid"] = resid
    d["seq_error"] = e
    d["seq_error_legmean"] = legmean
    d["resid_after_seq"] = resid - e     # what neither the fluxes nor the sequential error explain (Fig 2)
    d["bg_offset"] = legmean          # Fig 3 panel (a): leg means of the fitted sequential error
    d["joint_leg_offset"] = np.nan
    d.to_csv(f"{OUT}/receptors_ct.csv", index=False)
    print(f"receptors: χ² {sol['chi2']:.3f}, NYC box {s.tot(sol['mean'], 'nyc_box:total'):.1f}, "
          f"residual rms {np.sqrt(np.mean(resid ** 2)) * 1e3:.1f} ppb, sequential error rms {np.sqrt(np.mean(e ** 2)) * 1e3:.1f} ppb, "
          f"after removing it {np.sqrt(np.mean((resid - e) ** 2)) * 1e3:.1f} ppb",
          flush=True)


def part_whiten():
    """Whitened innovations w = G^(-1/2) d (symmetric, so independent of receptor order).

    Under a correct model (prior, Jacobian and error model) w is independent N(0, 1): no
    spatial or along-track structure, unit variance. Done for CT and, for comparison, M6
    (control data and R). Adds columns w (CT) and t_h (elapsed hours) to receptors_ct.csv and
    writes figures/ct/whitened_stats.csv (per flight: mean, variance, excess kurtosis,
    along-track lag-1 autocorrelation, fraction |w| > 3).
    """
    from scipy import stats
    from m6_factor_followups import m6_pieces
    s = Setup(CONTROL)

    def whiten(G, d):
        lam, V = np.linalg.eigh(G)
        return V @ ((V.T @ d) / np.sqrt(lam))

    w_ct = whiten(s.core + s.other + s.R(), s.d)
    meas, corr = m6_pieces(s.S)
    w_m6 = whiten(s.S.HSH + meas ** 2 * np.eye(s.S.n) + corr, s.S.d)
    rows = []
    for name, w in (("continuous-time error", w_ct), ("M6", w_m6)):
        for f in ["all"] + list(range(len(s.S.view.flight_ids))):
            m = np.ones(s.S.n, bool) if f == "all" else s.fl == f
            lag = []
            for g in (np.unique(s.fl) if f == "all" else [f]):
                o = np.flatnonzero(s.fl == g)
                o = o[np.argsort(s.tu[o], kind="stable")]
                lag.append(np.corrcoef(w[o][:-1], w[o][1:])[0, 1])
            rows.append(dict(model=name, flight="all" if f == "all" else s.S.view.flight_ids[f], n=int(m.sum()),
                             mean=w[m].mean(), var=w[m].var(), kurtosis=stats.kurtosis(w[m]),
                             lag1=float(np.mean(lag)), frac_gt3=float(np.mean(np.abs(w[m]) > 3))))
            if f == "all":
                print(f"{name:22s} var {w.var():.3f}  kurtosis {stats.kurtosis(w):+.2f}  lag-1 {np.mean(lag):+.3f}  "
                      f"|w|>3 {np.mean(np.abs(w) > 3):.2%}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/whitened_stats.csv", index=False)
    d = pd.read_csv(f"{OUT}/receptors_ct.csv")
    d["w"] = w_ct
    d["w_m6"] = w_m6
    t0 = pd.Series(s.tu).groupby(s.fl).transform("min").values
    d["t_h"] = (s.tu - t0) / 3600.0
    d.to_csv(f"{OUT}/receptors_ct.csv", index=False)


def part_priors():
    rows = []

    def row(s, sol, group, test):
        r = dict(group=group, test=test, prior_nyc=s.tot(s.ag["prior_mean"], "nyc_box:total"),
                 nyc=s.tot(sol["mean"], "nyc_box:total"), nyc_sd=s.tot(sol["sd"], "nyc_box:total"),
                 prior_core=s.tot(s.ag["prior_mean"], "core:total"), core=s.tot(sol["mean"], "core:total"),
                 core_sd=s.tot(sol["sd"], "core:total"), loglik=sol["loglik"], chi2=sol["chi2"])
        for n in s.names:
            r[f"mean:{n}"] = s.tot(sol["mean"], n); r[f"sd:{n}"] = s.tot(sol["sd"], n)
            r[f"prior:{n}"] = s.tot(s.ag["prior_mean"], n)
        rows.append(r)
        print(f"{group:45s} {test:36s} NYC {r['nyc']:6.1f} ± {r['nyc_sd']:4.1f}  core {r['core']:5.0f}  "
              f"χ² {r['chi2']:.3f}", flush=True)

    for lab, path in BUNDLES.items():
        s = Setup(path)
        inv = lab in ("M3T", "EDGAR", "EPA (GEPA)")
        row(s, s.solve(), "Prior inventory" if inv else "Prior correlation length", lab)
        if lab == "M3T":
            for a in ALPHAS:
                row(s, s.solve(alpha=a), "Prior-covariance scale α (core emissions)", f"α = {a:g}")
        if lab in MATCHED:
            row(s, s.solve(alpha=MATCHED[lab]), "Matched prior uncertainty (core-total σ as M3T)",
                f"{lab}, α = {MATCHED[lab]:.1f}")
        del s
    pd.DataFrame(rows).to_csv(f"{OUT}/prior_sensitivity_ct.csv", index=False)


def part_profiles():
    s = Setup(CONTROL)
    rows = []
    factors = [0.4, 0.55, 0.7, 0.85, 1.0, 1.2, 1.45, 1.75, 2.1, 2.6]
    for name in ("meas", "time", "b", "tau"):
        for f in factors:
            p = dict(P); p[name] = P[name] * f
            R = s.R(p)
            cf = cho_factor(s.core + s.other + R, lower=True, check_finite=False)
            q = float(s.d @ cho_solve(cf, s.d, check_finite=False))
            logdet = 2 * np.log(np.diag(cf[0])).sum()
            rows.append(dict(sigma=name, factor=f, value_ppb=p[name] * (1 if name == "tau" else 1e3),
                             fit=-0.5 * q, complexity=-0.5 * logdet,
                             loglik=-0.5 * (q + logdet + s.d.size * np.log(2 * np.pi)), chi2=q / s.d.size))
            print(f"{name:5s} ×{f:4.2f}  logL {rows[-1]['loglik']:10.1f}  χ² {q / s.d.size:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(f"{OUT}/sigma_likelihood_profiles_ct.csv", index=False)


def part_tower():
    import tower_evaluation as TE
    scen = TE.SCEN
    z = dict(np.load(scen, allow_pickle=False))
    plan = [("M3T", CONTROL, [("M3T + CT", 1.0), ("M3T + CT, α=4", 4.0), ("M3T + CT, α=16", 16.0)]),
            ("EDGAR", "runs/inv_edgar_6flight", [("EDGAR + CT", 1.0), ("EDGAR + CT, matched core σ", 36.5)]),
            ("EPA", "runs/inv_epa_6flight", [("EPA + CT", 1.0), ("EPA + CT, matched core σ", 31.7)]),
            ("M3T 20 km", "runs/m3t_corr20km_6flight", [("M3T + CT, prior corr. 20 km", 1.0)])]
    for _, path, cases in plan:
        s = Setup(path)
        V = []
        for lab, a in cases:
            R = s.R()
            cf = cho_factor(a * s.core + s.other + R, lower=True, check_finite=False)
            V.append(a * cho_solve(cf, s.d, check_finite=False))
        for (lab, _), dens in zip(cases, TE._posterior_density(s.S, np.column_stack(V))):
            z[lab] = dens
        print("  maps: " + ", ".join(lab for lab, _ in cases), flush=True)
        del s
    np.savez(scen, **z)


def main():
    os.makedirs(OUT, exist_ok=True)
    parts = sys.argv[1:] or ["receptors", "profiles", "priors", "tower"]
    for p in parts:
        print(f"=== {p}", flush=True)
        globals()[f"part_{p}"]()


if __name__ == "__main__":
    main()
