#!/usr/bin/env python3
"""How well are regional / category totals constrained, and by which legs?

Works from a saved observation-space solve (factors.npz: W = Sa Hᵀ, chol(G),
G = H Sa Hᵀ + R) -- no re-solve. For a total T = aᵀx (a = prior density x
cell area x unit conversion over the cells and category blocks in a region):

  prior var       aᵀ Sa a
  posterior var   aᵀ Sa a - uᵀ G⁻¹ u,          u = Wᵀa = H Sa a
  posterior shift T̂ - T_prior = uᵀ G⁻¹ d = Σ_i k_i d_i,  k = G⁻¹ u, d = z - H xa

so k_i d_i is receptor i's exact additive contribution to the shift; summed
by leg it shows which legs move each total. Leave-one-leg-out (LOO) re-solves
the totals exactly with each leg's rows/cols removed from G (the background is
built from all receptors either way, as in [background] exclude_legs, so this
is the same as a re-run with that leg excluded).

Validation printed: posterior means vs. figures/*/region_totals.csv-style
recomputation and report.json; posterior sd of the core total vs. report.json;
and (for the control) removing the |z|>5 legs reproduces the z5 run's totals.

Run from bayes_opt/:
  python scripts/aggregate_information.py runs/inv_m3t_6flight [runs/m3t_exlegs_z5_6flight ...]
Outputs (figures/exclude_legs/): aggregate_information_<bundle>.csv,
  leg_influence_<bundle>.csv, leg_influence_<bundle>.png
"""
from __future__ import annotations

import json
import os
import sys
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import cho_factor, cho_solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import inventory_comparison as IC  # noqa: E402

OUT = "figures/exclude_legs"
CONTROL = "runs/inv_m3t_6flight"
Z5_LEGS = {"20230726_1": [0, 2], "20230728_1": [0, 4, 6], "20230728_2": [0, 1], "20230809": [9]}
CONV = 1e-6 * 16.04 * 3.15576e7 / 1e9          # µmol/s -> Gg CH4/yr
REGIONS = {"core": None, "nyc_box": (40.4, 41.1, -74.3, -73.5)}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
C_POS, C_NEG = "#b52b2c", "#1757ac"


# ---------------------------------------------------------------- factors I/O
def npz_member(z, name, mmap=False):
    if not mmap:
        return np.load(z.open(name))
    info = z.getinfo(name)
    with z.open(name) as fh:
        v = np.lib.format.read_magic(fh)
        rd = np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(fh)
        hdr = fh.tell()
    with open(z.filename, "rb") as f:
        f.seek(info.header_offset + 26)
        n, m = (int(x) for x in np.frombuffer(f.read(4), "<u2"))
    return np.memmap(z.filename, dtype=dtype, mode="r", shape=shape, order="F" if fortran else "C",
                     offset=info.header_offset + 30 + n + m + hdr)


def leg_ids_all(b):
    """detect_legs id per receptor (bundle order, all 8078), original segmentation."""
    ids = np.full(b.resid.size, -1)
    fl = b.receptors["receptor_flight"].astype(int)
    for i, fid in enumerate(b.flight_ids):
        fm = fl == i
        lat, lon = b.receptors["receptor_lat"][fm], b.receptors["receptor_lon"][fm]
        t = np.asarray(IC._load_receptor_time(fid, IC.FLIGHT_DATA_DIR, lat, lon))
        o = np.argsort(t, kind="stable")
        cfg = b.cfg
        s = IC.detect_legs(lat[o], lon[o], t[o],
                           gap_seconds=cfg.get_float("background", "leg_gap_seconds", default=8.0),
                           min_leg_size=int(cfg.get_float("background", "leg_min_size", default=10)),
                           axis_deg=cfg.get_float("background", "leg_axis_deg", default=45.0))
        li = np.empty(fm.sum(), int); li[o] = s
        ids[fm] = li
    return fl, ids


def prepare(run):
    """One pass over W: aggregation operator pieces for every total.

    Returns a dict with U = Wᵀa (n_obs x n_agg), prior variance/mean of each
    total, the saved posterior mean of each total, d, the Cholesky factor of G,
    and names. U/pv/means are cached in <run>/aggregates_cache.npz.
    """
    name = os.path.basename(run.rstrip("/"))
    b = IC.Bundle(name, run)
    lay = json.load(open(f"{run}/layout.json"))
    blocks, sablk = lay["blocks"], lay["posterior"]["Sa"]["blocks"]
    z = zipfile.ZipFile(f"{run}/factors.npz")
    W = npz_member(z, "W.npy", mmap=True)
    n_state, n_obs = W.shape
    L = npz_member(z, "G_chol.npy")
    cats = lay["gridded_blocks"]

    # aggregation vectors a (n_state x n_agg), sparse
    import netCDF4
    ds = netCDF4.Dataset(f"{run}/fields.nc")
    lat_g, lon_g = np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:])
    act = np.asarray(ds["active"][:])
    alat, alon = lat_g[act // lon_g.size], lon_g[act % lon_g.size]
    area = (6371e3) ** 2 * np.radians(lat_g[1] - lat_g[0]) * np.radians(lon_g[1] - lon_g[0]) * np.cos(np.radians(alat))
    names, cols = [], []
    offs, s0 = {}, 0
    for blk in blocks:
        offs[blk["name"]] = (s0, blk["size"]); s0 += blk["size"]
    for reg, box in REGIONS.items():
        inreg = np.ones(act.size, bool) if box is None else (
            (alat >= box[0]) & (alat <= box[1]) & (alon >= box[2]) & (alon <= box[3]))
        tot = np.zeros(n_state)
        for c in cats:
            v = np.zeros(n_state)
            o, n = offs[c]
            v[o:o + n] = np.where(inreg, np.asarray(ds[f"groupprior_{c}"][:]) * area * CONV, 0.0)
            names.append(f"{reg}:{c}"); cols.append(v); tot += v
        names.append(f"{reg}:total"); cols.append(tot)
    A = np.column_stack(cols)                                     # n_state x n_agg (dense, ~40 MB)
    nz = np.flatnonzero(np.abs(A).sum(1) > 0)

    cache = f"{run}/aggregates_cache.npz"
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(f"{run}/factors.npz"):
        c = np.load(cache)
        U, pv, prior_mean, post_mean = c["U"], c["pv"], c["prior_mean"], c["post_mean"]
    else:
        U, pv, prior_mean, post_mean = None, None, None, None
    # u = Wᵀa  (n_obs x n_agg), one pass over W
    if U is None:
        U = np.zeros((n_obs, A.shape[1]))
        for r0 in range(0, nz.size, 4000):
            rows = nz[r0:r0 + 4000]
            U += np.asarray(W[rows]).T @ A[rows]

    # prior variance aᵀ Sa a, block by block
    if pv is None:
        xa = npz_member(z, "xa.npy"); mean = npz_member(z, "mean.npy")
        prior_mean, post_mean = A.T @ xa, A.T @ mean
        pv = np.zeros(A.shape[1])
        for i, (blk, cov) in enumerate(zip(blocks, sablk)):
            if blk["name"] not in cats:
                continue
            o, n = offs[blk["name"]]
            Ab = A[o:o + n]
            if cov["type"] == "diagonal":
                pv += ((Ab ** 2) * npz_member(z, f"Sa.b{i}.var.npy")[:, None]).sum(0)
            else:
                S = sp.csr_matrix((npz_member(z, f"Sa.b{i}.data.npy"), npz_member(z, f"Sa.b{i}.indices.npy"),
                                   npz_member(z, f"Sa.b{i}.indptr.npy")), shape=tuple(cov["shape"]))
                pv += np.einsum("ij,ij->j", Ab, S @ Ab)

        np.savez(cache, U=U, pv=pv, prior_mean=prior_mean, post_mean=post_mean)
    keep = b.good
    assert keep.sum() == n_obs
    d = (b.receptors["enhancement"] - b.receptors["prior_modeled"])[keep]
    return dict(name=name, b=b, L=L, U=U, pv=pv, prior_mean=prior_mean, post_mean=post_mean,
                d=d, names=names, n_obs=n_obs, n_state=n_state, keep=keep)


def analyse(run, ctl_ids=None):
    P = prepare(run)
    name, b, L, U, pv, d, names = P["name"], P["b"], P["L"], P["U"], P["pv"], P["d"], P["names"]
    n_obs, n_state, keep = P["n_obs"], P["n_state"], P["keep"]
    prior_mean, post_mean = P["prior_mean"], P["post_mean"]
    K = cho_solve((L, True), U)                                   # G⁻¹ u
    shift = K.T @ d
    post_var = pv - np.einsum("ij,ij->j", U, K)
    chk = np.abs(prior_mean + shift - post_mean).max()

    tab = pd.DataFrame(dict(quantity=names, prior=prior_mean, posterior=post_mean,
                            prior_sd=np.sqrt(pv), posterior_sd=np.sqrt(np.clip(post_var, 0, None))))
    tab["variance_reduction"] = 1 - tab.posterior_sd ** 2 / tab.prior_sd ** 2
    tab["shift_in_prior_sd"] = (tab.posterior - tab.prior) / tab.prior_sd
    rep = json.load(open(f"{run}/report.json"))
    print(f"\n=== {name}: n_obs {n_obs}, n_state {n_state}")
    print(f"check: prior + Σ k_i d_i vs saved posterior mean, max |diff| {chk:.2e} Gg/yr")
    print(f"check: core total posterior sd {tab.set_index('quantity').loc['core:total', 'posterior_sd']:.2f} "
          f"vs report.json {rep['posterior_stddev'][-1] * CONV:.2f}; posterior mean "
          f"{tab.set_index('quantity').loc['core:total', 'posterior']:.2f} vs {rep['posterior'][-1] * CONV:.2f}")
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    tab.to_csv(f"{OUT}/aggregate_information_{name}.csv", index=False)

    # per-leg contributions + exact leave-one-leg-out
    fl_all, ids_all = ctl_ids
    fl, ids = fl_all[keep], ids_all[keep]
    Lt = np.tril(L)                    # cho_factor leaves junk in the unused triangle
    G = Lt @ Lt.T
    del Lt
    legs = sorted({(int(f), int(l)) for f, l in zip(fl, ids)})
    rows = []
    for f, l in legs:
        m = (fl == f) & (ids == l)
        contrib = (K[m] * d[m, None]).sum(0)
        k = ~m
        cf = cho_factor(G[np.ix_(k, k)], lower=True)
        loo = prior_mean + U[k].T @ cho_solve(cf, d[k])
        rows.append(dict(flight=b.flight_ids[f], leg=l, n=int(m.sum()),
                         **{f"contrib:{q}": v for q, v in zip(names, contrib)},
                         **{f"loo_change:{q}": v for q, v in zip(names, loo - post_mean)}))
    legtab = pd.DataFrame(rows)
    legtab.to_csv(f"{OUT}/leg_influence_{name}.csv", index=False)
    return name, b, tab, legtab, (G, U, d, prior_mean, fl, ids, names)


def concentration(x):
    """fewest legs whose |contribution| covers 50% / 80% of Σ|contribution|."""
    a = np.sort(np.abs(x))[::-1]; c = np.cumsum(a) / a.sum()
    return int(np.searchsorted(c, 0.5) + 1), int(np.searchsorted(c, 0.8) + 1)


def report_legs(name, legtab, tab):
    print(f"\n--- {name}: which legs move each total (additive shift contributions, Gg/yr)")
    for q in ["nyc_box:total", "nyc_box:natural_gas", "core:total", "core:natural_gas",
              "core:landfill", "core:wastewater", "core:other"]:
        c = legtab[f"contrib:{q}"].values
        shift = c.sum()
        n50, n80 = concentration(c)
        top = legtab.assign(c=c).reindex(np.argsort(-np.abs(c)))[:5]
        tops = ", ".join(f"{r.flight}:{r.leg} {r.c:+.1f}" for r in top.itertuples())
        loo = legtab[f"loo_change:{q}"].values
        j = np.argmax(np.abs(loo))
        print(f"  {q:20s} shift {shift:+7.1f} | {n50} legs give 50%, {n80} give 80% of Σ|contrib| "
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
        ax.plot(x, -loo, "o", ms=5, mfc="white", mec=INK, mew=1.2,
                label="− (change when leg is left out)")
        for xi in x[z5]:
            ax.axvspan(xi - 0.45, xi + 0.45, color="#f47230", alpha=0.15, lw=0, zorder=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{q}: shift {c.sum():+.1f} Gg/yr (shaded = |z|>5 leg)", fontsize=9, color=INK, loc="left")
        ax.set_ylabel("Gg CH₄/yr", fontsize=8, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=7); ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    # flight separators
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
    ctl = IC.Bundle("ctl", CONTROL)
    ctl_ids = leg_ids_all(ctl)
    for run in runs:
        name, b, tab, legtab, (G, U, d, prior_mean, fl, ids, names) = analyse(run, ctl_ids)
        report_legs(name, legtab, tab)
        plot_legs(name, legtab)
        if os.path.abspath(run) == os.path.abspath(CONTROL):
            # validation: drop the |z|>5 legs from the control's factors -> z5 run
            drop = np.zeros(fl.size, bool)
            for f, legs in Z5_LEGS.items():
                drop |= (fl == b.flight_ids.index(f)) & np.isin(ids, legs)
            k = ~drop
            pred = prior_mean + U[k].T @ cho_solve(cho_factor(G[np.ix_(k, k)], lower=True), d[k])
            z5 = pd.read_csv(f"{OUT}/aggregate_information_m3t_exlegs_z5_6flight.csv") \
                if os.path.exists(f"{OUT}/aggregate_information_m3t_exlegs_z5_6flight.csv") else None
            print(f"\nvalidation: control factors with the 8 |z|>5 legs removed ({drop.sum()} receptors)")
            for q, p in zip(names, pred):
                ref = "" if z5 is None else f"  z5 run {z5.set_index('quantity').loc[q, 'posterior']:.2f}"
                print(f"  {q:20s} predicted {p:8.2f}{ref}")


if __name__ == "__main__":
    main()
