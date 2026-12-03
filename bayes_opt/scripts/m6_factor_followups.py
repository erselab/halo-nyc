#!/usr/bin/env python3
"""Follow-ups to the M6 error model, all exact from saved factors (§36).

M6 = measurement σ + jointly solved per-leg offsets + 40 km along-track
mismatch (σ's from figures/leg_structure/leg_error_structure_M0M2M6M7.csv),
prior-covariance scale α = 1.

  robust      Student-t errors on the white (measurement) part of M6's R, by EM:
              R(w) = s² diag(1/w) + σ_leg² B Bᵀ + b² C40; E-step w_i =
              (ν+1)/(ν + E[ε_i²]/s²) with E[ε_i²] = ε̂_i² + Var(ε_i|d),
              ε̂ = s² diag(1/w) G⁻¹ d; M-step s² = mean(w E[ε²]). ν = 3, 5, 10.
  priors      EDGAR, EPA and 5/20 km prior correlation re-solved under M6 (each
              bundle's own factors) with the log marginal likelihood (evidence)
              p(z | prior, R) -- comparable across priors since the data z are the same.
  facilities  one extra point-source parameter per candidate facility near the
              shape-matching positive plume blobs (§35.1): footprint column h read
              from the Jacobians at the facility's cell, prior q ~ N(0, σ_q²) with
              σ_q = 2000 t CH4/yr spread over the cell. Exact (Woodbury):
              q̂ = σ_q² hᵀG⁻¹d / (1 + σ_q² hᵀG⁻¹h); Δlog L = ½[σ_q²(hᵀG⁻¹d)²/(1+σ_q²hᵀG⁻¹h)
              − log(1+σ_q² hᵀG⁻¹h)]; flux totals shift by −Uᵀ G⁻¹ h q̂.

  matched     EDGAR / EPA with the core-emission prior covariance scaled (α) to match
              M3T's absolute prior uncertainty (core-total σ, NYC-box σ, or total emission
              prior signal), re-solved under M6; offsets and buffer keep their own σ.

Run from bayes_opt/:  python scripts/m6_factor_followups.py [robust] [priors] [facilities] [matched]
Outputs: figures/m6/robust_m6.csv, priors_m6.csv, facilities_m6.csv (+ printed summaries)
"""
import os
import sys

import numpy as np
import pandas as pd
import netCDF4
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import FactorSolver  # noqa: E402
from halo_oe.flux import cell_areas_m2  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
FLIGHT_DATA_DIR = "/scratch/scrowel3_lab/halo-nyc/flight_data"
JAC_DIR = "/scratch/scrowel3_lab/halo-nyc/stilt/harvard_jacobians"
LEGCSV = "figures/leg_structure/leg_error_structure_M0M2M6M7.csv"
OUT = "figures/m6"
SHOW = ["nyc_box:total", "nyc_box:natural_gas", "nyc_box:wastewater", "core:total", "core:natural_gas",
        "core:landfill", "core:wastewater", "core:other"]
T_TO_UMOL_S = 1e12 / 16.04 / 3.15576e7
PRIOR_BUNDLES = {"M3T (control)": CONTROL, "EDGAR": "runs/inv_edgar_6flight", "EPA (GEPA)": "runs/inv_epa_6flight",
                 "M3T, prior corr. 5 km": "runs/m3t_corr5km_6flight",
                 "M3T, prior corr. 20 km": "runs/m3t_corr20km_6flight",
                 "M3T, natural gas 20 km only": "runs/m3t_corr_ng20_6flight",
                 "M3T, landfill/wastewater/other 20 km": "runs/m3t_corr_rest20_6flight"}
BLOBS = ["20230726_2#32", "20230728_1#59", "20230728_1#48", "20230728_1#46", "20230805#97"]
SIGMA_Q_T = 2000.0


def m6_params():
    t = pd.read_csv(LEGCSV)
    r = t[t.model.str.startswith("M6")].iloc[0]
    return r["p:meas"], r["p:leg"], r["p:b"]


def m6_pieces(S):
    meas, leg, b = m6_params()
    ids, _ = S.view.legs(FLIGHT_DATA_DIR)
    key = (S.view.flight * 1000 + ids)[S.used]
    B = (key[:, None] == np.unique(key)[None, :]).astype(float)
    corr = leg ** 2 * (B @ B.T) + b ** 2 * S.mdm_correlation(40.0)   # everything but the white term
    return meas, corr


def totals(names, mean, sd):
    m, s = dict(zip(names, mean)), dict(zip(names, sd))
    return {**{f"mean:{q}": m[q] for q in SHOW}, **{f"sd:{q}": s[q] for q in SHOW}}


def fmt(row):
    return " | ".join(f"{q.split(':')[0][:4]}:{q.split(':')[1][:6]} {row['mean:' + q]:.1f}±{row['sd:' + q]:.1f}"
                      for q in SHOW[:5])


# ------------------------------------------------------------------ robust
def robust(S, ag):
    meas, corr = m6_pieces(S)
    d, n = S.d, S.n
    rows = []
    gauss = S.solve(R=meas ** 2 * np.eye(n) + corr, aggregates=ag, residuals=True)
    rows.append(dict(model="M6 Gaussian", nu=np.inf, s=meas, n_w_lt_0p3=0, n_w_lt_0p1=0, min_w=1.0,
                     chi2=gauss.chi2, **totals(gauss.names, gauss.mean, gauss.sd)))
    # blob membership for overlap counts
    import plume_source_attribution as PSA
    blobs = PSA.find_blobs(S.view, 3.5)
    in_blob = np.zeros(S.view.flight.size, bool)
    for bl in blobs:
        in_blob[bl["members"]] = True
    in_blob = in_blob[S.used]
    weights = {}
    for nu in (3.0, 5.0, 10.0):
        w = np.ones(n); s2 = meas ** 2
        for it in range(40):
            Rw = np.diag(s2 / w) + corr
            G = S.HSH + Rw
            cf = cho_factor(G, lower=True, check_finite=False)
            Gd = cho_solve(cf, d, check_finite=False)
            Gi_diag = np.diag(cho_solve(cf, np.eye(n), check_finite=False))
            eps = (s2 / w) * Gd
            var = s2 / w - (s2 / w) ** 2 * Gi_diag
            e2 = eps ** 2 + np.clip(var, 0, None)
            w_new = (nu + 1) / (nu + e2 / s2)
            s2_new = np.mean(w_new * e2)
            done = np.abs(w_new - w).max() < 1e-4 and abs(s2_new - s2) / s2 < 1e-5
            w, s2 = w_new, s2_new
            if done:
                break
        sol = S.solve(R=np.diag(s2 / w) + corr, aggregates=ag, residuals=True)
        weights[nu] = w
        low = w < 0.3
        rows.append(dict(model=f"M6 Student-t ν={nu:g}", nu=nu, s=np.sqrt(s2), iterations=it + 1,
                         n_w_lt_0p3=int(low.sum()), n_w_lt_0p1=int((w < 0.1).sum()), min_w=float(w.min()),
                         frac_low_in_blobs=float(in_blob[low].mean()) if low.any() else np.nan,
                         chi2=sol.chi2, **totals(sol.names, sol.mean, sol.sd)))
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{OUT}/robust_m6.csv", index=False)
    pd.DataFrame({f"w_nu{int(k)}": v for k, v in weights.items()}).to_csv(f"{OUT}/robust_m6_weights.csv", index=False)
    print("\n=== robust (Student-t on the white part of M6's R)")
    for r in tab.to_dict("records"):
        print(f"  {r['model']:20s} s={r['s']:.4f}  w<0.3: {r['n_w_lt_0p3']:4d} (w<0.1: {r['n_w_lt_0p1']:3d}, "
              f"in blobs {r.get('frac_low_in_blobs', np.nan):.0%})  | {fmt(r)}")
    print(f"  ({int(in_blob.sum())} receptors are in §35.1 blobs)")


# ------------------------------------------------------------------ priors
def priors():
    rows = []
    for label, path in PRIOR_BUNDLES.items():
        S = FactorSolver(path)
        ag = S.aggregates()
        meas, corr = m6_pieces(S)
        m6 = S.solve(R=meas ** 2 * np.eye(S.n) + corr, aggregates=ag, residuals=True)
        ref = S.solve(aggregates=ag)
        pm = dict(zip(ag["names"], ag["prior_mean"]))
        rows.append(dict(prior=label, loglik_m6=m6.loglik, chi2_m6=m6.chi2, dofs_m6=m6.dofs,
                         loglik_ref=ref.loglik,
                         **{f"prior:{q}": pm[q] for q in SHOW},
                         **{f"ref_mean:{q}": v for q, v in zip(ref.names, ref.mean) if q in SHOW},
                         **totals(m6.names, m6.mean, m6.sd)))
        print(f"  done {label}", flush=True)
    tab = pd.DataFrame(rows)
    tab["d_loglik_m6_vs_control"] = tab.loglik_m6 - tab.loglik_m6.iloc[0]
    tab.to_csv(f"{OUT}/priors_m6.csv", index=False)
    print("\n=== priors under M6 (evidence relative to the M3T control under M6)")
    for r in tab.to_dict("records"):
        print(f"  {r['prior']:24s} Δlog evidence {r['d_loglik_m6_vs_control']:+8.1f}  χ² {r['chi2_m6']:.3f} | "
              f"core prior {r['prior:core:total']:.0f} → ref {r['ref_mean:core:total']:.0f} → M6 "
              f"{r['mean:core:total']:.0f}±{r['sd:core:total']:.0f} | NYC prior {r['prior:nyc_box:total']:.0f} → "
              f"ref {r['ref_mean:nyc_box:total']:.0f} → M6 {r['mean:nyc_box:total']:.0f}±{r['sd:nyc_box:total']:.0f}")


# ------------------------------------------------------------------ facilities
def facility_columns(S, latlon):
    """Footprints (ppm per µmol m⁻² s⁻¹) of every fitted receptor at the cells containing
    each (lat, lon); one orthogonal read per flight. Returns (H [n x k], cell indices)."""
    H = np.zeros((S.view.flight.size, len(latlon)))
    cells = None
    for i, fid in enumerate(S.view.flight_ids):
        with netCDF4.Dataset(f"{JAC_DIR}/{fid}.nc") as ds:
            ds.set_auto_mask(False)
            if cells is None:
                glat = np.asarray(ds["emissions_lat"][:]); glon = np.asarray(ds["emissions_lon"][:])
                cells = [(int(np.abs(glat - la).argmin()), int(np.abs(glon - lo).argmin())) for la, lo in latlon]
                ua = sorted({c[0] for c in cells}); ub = sorted({c[1] for c in cells})
            blk = np.asarray(ds["jacobian"][:, ua, ub], dtype=float)        # receptors x |ua| x |ub|
            H[S.view.flight == i] = np.stack([blk[:, ua.index(a), ub.index(b)] for a, b in cells], axis=1)
        print(f"    read footprints for {fid}", flush=True)
    return H[S.used], cells


def facilities(S, ag):
    meas, corr = m6_pieces(S)
    G = S.HSH + meas ** 2 * np.eye(S.n) + corr
    cf = cho_factor(G, lower=True, check_finite=False)
    Gd = cho_solve(cf, S.d, check_finite=False)
    base = S.solve(R=meas ** 2 * np.eye(S.n) + corr, aggregates=ag)
    nyc = ag["names"].index("nyc_box:total")
    cand = pd.read_csv("figures/plume_sources/candidates.csv")
    cand = cand[cand.blob.isin(BLOBS) & (cand.sector != "prior_cell")]
    cand = (cand.sort_values("rank_score", ascending=False).groupby("blob").head(4)
            .drop_duplicates(subset=["name", "lat", "lon"]))
    areas = cell_areas_m2(S.view.grid)
    rows = []
    Hc, cells = facility_columns(S, list(zip(cand.lat, cand.lon)))
    for k, c in enumerate(cand.itertuples()):
        h = Hc[:, k]; a, b = cells[k]
        area = areas[a, b]
        sq = SIGMA_Q_T * T_TO_UMOL_S / area                 # prior σ as flux density
        Gh = cho_solve(cf, h, check_finite=False)
        hGh, hGd = float(h @ Gh), float(h @ Gd)
        den = 1 + sq ** 2 * hGh
        q = sq ** 2 * hGd / den
        qsd = sq / np.sqrt(den)
        dll = 0.5 * (sq ** 2 * hGd ** 2 / den - np.log(den))
        dT = -(ag["U"].T @ Gh) * q                           # shift in every total (Gg/yr)
        to_t = area / T_TO_UMOL_S
        rows.append(dict(blob=c.blob, source=c.source, name=c.name, lat=c.lat, lon=c.lon,
                         reported_t_yr=c.t_ch4_yr,
                         sensitivity_max_ppm_per_1000t=float(h.max() * 1000 * T_TO_UMOL_S / area),
                         extra_t_yr=q * to_t, extra_sd_t_yr=qsd * to_t, z=q / qsd, d_loglik=dll,
                         d_nyc_box_flux_state=float(dT[nyc]),
                         in_nyc_box=bool(40.4 <= c.lat <= 41.1 and -74.3 <= c.lon <= -73.5)))
        print(f"  {c.blob:14s} {str(c.name)[:34]:34s} extra {q * to_t:+8.0f} ± {qsd * to_t:6.0f} t/yr "
              f"(z {q / qsd:+.1f}), Δlog L {dll:+6.2f}, NYC box (inventory part) {dT[nyc]:+.2f} Gg/yr", flush=True)
    tab = pd.DataFrame(rows)
    tab["class"] = cand["class"].values
    tab.to_csv(f"{OUT}/facilities_m6.csv", index=False)
    print(f"\n  base M6 NYC box {base.mean[nyc]:.1f} ± {base.sd[nyc]:.1f}; prior σ_q = {SIGMA_Q_T:.0f} t/yr; "
          f"Δlog L > 2 (≈ 2σ) in {int((tab.d_loglik > 2).sum())} of {len(tab)} facility tests")


def emission_split(S):
    """HSH split into (core emission blocks, everything else = per-flight offsets + buffer)."""
    lay = S.F["layout"]; W = S.F["arrays"]["W"]
    other = np.zeros_like(S.HSH)
    s0 = 0
    for i, (blk, cov) in enumerate(zip(lay["blocks"], lay["posterior"]["Sa"]["blocks"])):
        n = blk["size"]
        if blk["name"] not in lay["gridded_blocks"]:
            assert cov["type"] == "diagonal", blk["name"]
            var = np.asarray(S.F["arrays"][f"Sa.b{i}.var"])
            Wb = np.asarray(W[s0:s0 + n])                       # var * H_bᵀ  (n x n_obs)
            other += Wb.T @ (Wb / var[:, None])                 # H_b S_b H_bᵀ
        s0 += n
    return S.HSH - other, other


def matched():
    """EDGAR / EPA with the core-emission prior covariance scaled (α) so their absolute
    prior uncertainty matches M3T's, re-solved under M6."""
    ref = FactorSolver(CONTROL); ag_ref = ref.aggregates()
    pv_ref = dict(zip(ag_ref["names"], ag_ref["prior_var"]))
    core_ref, _ = emission_split(ref)
    sig_ref = np.trace(core_ref)
    rows = []
    for label, path in [("M3T (control)", CONTROL), ("EDGAR", "runs/inv_edgar_6flight"),
                        ("EPA (GEPA)", "runs/inv_epa_6flight")]:
        S = FactorSolver(path); ag = S.aggregates()
        meas, corr = m6_pieces(S)
        core, other = emission_split(S)
        pv = dict(zip(ag["names"], ag["prior_var"]))
        pm = dict(zip(ag["names"], ag["prior_mean"]))
        alphas = {"as configured (α = 1)": 1.0,
                  "match M3T core-total prior σ": pv_ref["core:total"] / pv["core:total"],
                  "match M3T NYC-box prior σ": pv_ref["nyc_box:total"] / pv["nyc_box:total"],
                  "match M3T emission prior signal": sig_ref / np.trace(core)}
        for how, a in alphas.items():
            G = a * core + other + meas ** 2 * np.eye(S.n) + corr
            cf = cho_factor(G, lower=True, check_finite=False)
            Gd = cho_solve(cf, S.d, check_finite=False)
            Ua = a * ag["U"]
            K = cho_solve(cf, Ua, check_finite=False)
            mean = ag["prior_mean"] + Ua.T @ Gd
            sd = np.sqrt(np.clip(a * ag["prior_var"] - np.einsum("ij,ij->j", Ua, K), 0, None))
            ll = -0.5 * (S.d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + S.n * np.log(2 * np.pi))
            dofs = S.n - np.trace(cho_solve(cf, meas ** 2 * np.eye(S.n) + corr, check_finite=False))
            t = totals(ag["names"], mean, sd)
            neg = [q.split(":")[1] for q in ag["names"] if q.startswith(("core:", "nyc_box:"))
                   and dict(zip(ag["names"], mean))[q] < 0]
            rows.append(dict(prior=label, scaling=how, alpha=a, loglik=ll, dofs=dofs,
                             prior_sd_core=np.sqrt(a * pv["core:total"]), prior_sd_nyc=np.sqrt(a * pv["nyc_box:total"]),
                             prior_core=pm["core:total"], prior_nyc=pm["nyc_box:total"],
                             negative_totals=",".join(sorted(set(neg))), **t))
            if label.startswith("M3T"):
                break                                            # M3T is the reference: α = 1 only
        print(f"  done {label}", flush=True)
    tab = pd.DataFrame(rows)
    tab["d_loglik_vs_m3t"] = tab.loglik - tab.loglik.iloc[0]
    tab.to_csv(f"{OUT}/priors_matched_m6.csv", index=False)
    print("\n=== EDGAR / EPA with M3T-matched absolute prior uncertainty, under M6")
    for r in tab.to_dict("records"):
        print(f"  {r['prior']:14s} {r['scaling']:33s} α={r['alpha']:6.1f} DOFS {r['dofs']:5.1f} Δlog ev {r['d_loglik_vs_m3t']:+7.1f} | "
              f"core {r['prior_core']:.0f}±{r['prior_sd_core']:.0f} → {r['mean:core:total']:.0f}±{r['sd:core:total']:.0f} | "
              f"NYC {r['prior_nyc']:.0f}±{r['prior_sd_nyc']:.0f} → {r['mean:nyc_box:total']:.0f}±{r['sd:nyc_box:total']:.0f} | "
              f"NYC gas {r['mean:nyc_box:natural_gas']:.0f} | core gas {r['mean:core:natural_gas']:.0f}, lf {r['mean:core:landfill']:.0f}, "
              f"ww {r['mean:core:wastewater']:.0f}, other {r['mean:core:other']:.0f}"
              + (f" | NEGATIVE: {r['negative_totals']}" if r["negative_totals"] else ""))


def partition():
    """Exact split of the innovation d = z − H xa into what the M6 solve assigns to each
    model component, as the core-emission prior is loosened (α):
        d = α HSH_core G⁻¹d  (emissions)  +  HSH_bc G⁻¹d  (per-flight offset)
          + HSH_buf G⁻¹d (buffer) + σ_leg² BBᵀ G⁻¹d (joint leg offsets)
          + b² C40 G⁻¹d (40 km mismatch) + s² G⁻¹d (white noise).
    The fixed background (planar fit + pre-fitted leg offsets) is computed before the
    solve and does not change. The posterior residual z − Hx̂ (flux, offset, buffer
    fitted) is the sum of the last three."""
    meas, leg, b = m6_params()
    cases = [("M3T (control)", CONTROL, [1, 4, 16]), ("EDGAR", "runs/inv_edgar_6flight", [1, 36.5, 101.7]),
             ("EPA (GEPA)", "runs/inv_epa_6flight", [1, 31.7, 66.9])]
    rows, flights = [], []
    for label, path, alphas in cases:
        S = FactorSolver(path); ag = S.aggregates()
        core, other = emission_split(S)
        fl = S.view.flight[S.used]
        bc_sd = S.view.cfg.get_float("offset", "stddev")
        HSH_bc = bc_sd ** 2 * (fl[:, None] == fl[None, :])
        HSH_buf = other - HSH_bc
        ids, _ = S.view.legs(FLIGHT_DATA_DIR)
        key = (S.view.flight * 1000 + ids)[S.used]
        B = (key[:, None] == np.unique(key)[None, :]).astype(float)
        Rleg, R40, Rw = leg ** 2 * (B @ B.T), b ** 2 * S.mdm_correlation(40.0), meas ** 2 * np.eye(S.n)
        nyc = ag["names"].index("nyc_box:total")
        base_parts = None
        for a in alphas:
            G = a * core + other + Rw + Rleg + R40
            cf = cho_factor(G, lower=True, check_finite=False)
            Gd = cho_solve(cf, S.d, check_finite=False)
            parts = {"emissions": a * core @ Gd, "flight offset": HSH_bc @ Gd, "buffer": HSH_buf @ Gd,
                     "joint leg offsets": Rleg @ Gd, "40 km mismatch": R40 @ Gd, "white": Rw @ Gd}
            assert np.abs(sum(parts.values()) - S.d).max() < 1e-9
            resid = parts["joint leg offsets"] + parts["40 km mismatch"] + parts["white"]
            nyc_post = ag["prior_mean"][nyc] + a * ag["U"][:, nyc] @ Gd
            if base_parts is None:
                base_parts = parts
            row = dict(prior=label, alpha=a, nyc_box=nyc_post,
                       **{f"rms:{k}": np.sqrt(np.mean(v ** 2)) * 1e3 for k, v in parts.items()},
                       **{f"mean:{k}": np.mean(v) * 1e3 for k, v in parts.items()},
                       resid_rms_ppb=np.sqrt(np.mean(resid ** 2)) * 1e3,
                       corr_resid_vs_alpha1=np.corrcoef(resid, sum(base_parts[k] for k in
                                                        ("joint leg offsets", "40 km mismatch", "white")))[0, 1],
                       **{f"gain_from:{k}": np.mean((base_parts[k] - parts[k]) * np.sign(base_parts["emissions"].mean()))
                          * 1e3 for k in parts if k != "emissions"})
            rows.append(row)
            for i, fid in enumerate(S.view.flight_ids):
                m = fl == i
                flights.append(dict(prior=label, alpha=a, flight=fid,
                                    **{k: v[m].mean() * 1e3 for k, v in parts.items()}))
        print(f"  done {label}", flush=True)
    tab = pd.DataFrame(rows); ft = pd.DataFrame(flights)
    tab.to_csv(f"{OUT}/partition_m6.csv", index=False); ft.to_csv(f"{OUT}/partition_m6_by_flight.csv", index=False)
    comps = ["emissions", "flight offset", "buffer", "joint leg offsets", "40 km mismatch", "white"]
    pd.set_option("display.width", 250)
    print("\n=== mean over receptors of each component (ppb; sums to mean innovation)")
    print(tab[["prior", "alpha", "nyc_box"] + [f"mean:{k}" for k in comps]].round(2).to_string(index=False))
    print("\n=== RMS of each component (ppb) and posterior residual")
    print(tab[["prior", "alpha"] + [f"rms:{k}" for k in comps] + ["resid_rms_ppb", "corr_resid_vs_alpha1"]]
          .round(2).to_string(index=False))
    print("\n=== per-flight mean (ppb): emissions vs flight offset vs joint leg offsets vs 40 km")
    piv = ft.pivot_table(index=["prior", "alpha"], columns="flight",
                         values=["emissions", "flight offset", "40 km mismatch"]).round(1)
    print(piv.to_string())


def offset_sigma():
    """Does a tighter per-flight background-offset prior break the emission/background
    degeneracy (§36.7)? Offset σ in {20 (configured), 10, 5, 2, 1} ppb × emission-prior
    scale α, for M3T, EDGAR, EPA, under M6. Exact: G = α HSH_core + (σ/σ0)² HSH_bc
    + HSH_buf + R_M6."""
    meas, leg, b = m6_params()
    cases = [("M3T (control)", CONTROL, [1, 4, 16]), ("EDGAR", "runs/inv_edgar_6flight", [1, 36.5, 101.7]),
             ("EPA (GEPA)", "runs/inv_epa_6flight", [1, 31.7, 66.9])]
    sigmas = [0.020, 0.010, 0.005, 0.002, 0.001]
    rows = []
    for label, path, alphas in cases:
        S = FactorSolver(path); ag = S.aggregates()
        core, other = emission_split(S)
        fl = S.view.flight[S.used]
        sd0 = S.view.cfg.get_float("offset", "stddev")
        same = (fl[:, None] == fl[None, :]).astype(float)
        HSH_buf = other - sd0 ** 2 * same
        ids, _ = S.view.legs(FLIGHT_DATA_DIR)
        key = (S.view.flight * 1000 + ids)[S.used]
        B = (key[:, None] == np.unique(key)[None, :]).astype(float)
        R = meas ** 2 * np.eye(S.n) + leg ** 2 * (B @ B.T) + b ** 2 * S.mdm_correlation(40.0)
        names = ag["names"]
        for sd in sigmas:
            for a in alphas:
                G = a * core + sd ** 2 * same + HSH_buf + R
                cf = cho_factor(G, lower=True, check_finite=False)
                Gd = cho_solve(cf, S.d, check_finite=False)
                Ua = a * ag["U"]
                K = cho_solve(cf, Ua, check_finite=False)
                mean = ag["prior_mean"] + Ua.T @ Gd
                sdv = np.sqrt(np.clip(a * ag["prior_var"] - np.einsum("ij,ij->j", Ua, K), 0, None))
                ll = -0.5 * (S.d @ Gd + 2 * np.log(np.diag(cf[0])).sum() + S.n * np.log(2 * np.pi))
                offs = [sd ** 2 * Gd[fl == i].sum() * 1e3 for i in range(len(S.view.flight_ids))]
                m, v = dict(zip(names, mean)), dict(zip(names, sdv))
                rows.append(dict(prior=label, offset_sd_ppb=sd * 1e3, alpha=a, loglik=ll,
                                 chi2=float(S.d @ Gd) / S.n,
                                 nyc=m["nyc_box:total"], nyc_sd=v["nyc_box:total"],
                                 nyc_gas=m["nyc_box:natural_gas"], core=m["core:total"], core_sd=v["core:total"],
                                 core_gas=m["core:natural_gas"],
                                 offsets_ppb=" ".join(f"{o:+.1f}" for o in offs)))
        print(f"  done {label}", flush=True)
    tab = pd.DataFrame(rows)
    ref = tab[(tab.prior == "M3T (control)") & (tab.offset_sd_ppb == 20) & (tab.alpha == 1)].loglik.iloc[0]
    tab["d_loglik"] = tab.loglik - ref
    tab.to_csv(f"{OUT}/offset_sigma_m6.csv", index=False)
    pd.set_option("display.width", 250)
    for q, lab in (("nyc", "NYC box (Gg/yr)"), ("core", "core total (Gg/yr)"), ("nyc_gas", "NYC natural gas"),
                   ("d_loglik", "Δ log evidence vs M3T, 20 ppb, α=1")):
        print(f"\n=== {lab}: rows = prior × α, columns = per-flight offset prior σ (ppb)")
        print(tab.pivot_table(index=["prior", "alpha"], columns="offset_sd_ppb", values=q, sort=False)
              [[20.0, 10.0, 5.0, 2.0, 1.0]].round(1).to_string())
    print("\n=== fitted per-flight offsets (ppb), α = 1")
    print(tab[tab.alpha == 1][["prior", "offset_sd_ppb", "offsets_ppb"]].to_string(index=False))


def main():
    parts = sys.argv[1:] or ["robust", "priors", "facilities"]
    os.makedirs(OUT, exist_ok=True)
    if "robust" in parts or "facilities" in parts:
        S = FactorSolver(CONTROL); ag = S.aggregates()
        if "robust" in parts:
            robust(S, ag)
        if "facilities" in parts:
            print("\n=== single-facility tests under M6")
            facilities(S, ag)
    if "priors" in parts:
        priors()
    if "matched" in parts:
        matched()
    if "partition" in parts:
        partition()
    if "offset_sigma" in parts:
        offset_sigma()


if __name__ == "__main__":
    main()
