"""Prior-inventory sensitivity of the joint 6-flight inversion
(RESIDUAL_INVESTIGATION.md §26.1).

Compares bundles produced by ``scripts/run_inventory_comparison.sh`` (EDGAR,
EPA, and an M3T control re-solved with current code), optionally alongside
the original reference bundle ``runs/legtest_legoffset_6flight``. Pitt is not
run (equivalent to M3T).

Questions answered, in order:
  1. Totals      -- per-category and total prior/posterior (Gg CH4/yr), scale
                    factors, chi^2, DOFS. Does the posterior total converge
                    across priors (data-driven) or track the prior?
  2. Regions     -- prior/posterior totals (means only) over the core and the
                    NYC box, recomputed from the saved fields; cross-checked
                    against report.json so the aggregation is trusted.
  3. Residuals   -- per-flight posterior bias/RMS, and the cross-inventory
                    correlation of the receptor residual pattern. High
                    correlation => residual structure is prior-independent.
  4. Legs        -- §24's correlation-aware leg-mean z-test, prior
                    innovation and posterior, for every inventory side by side.
  5. Clusters    -- §9's residual clusters, detected on the reference
                    inventory (m3t), then for each: prior density near it in
                    every inventory (does EDGAR/EPA put mass where M3T has
                    none?) and the mean posterior residual there under each
                    prior (does that mass close the gap?).

No re-solve and no factors.npz read (32 GB per bundle): everything comes from
report.json, fields.nc and posterior.nc. Posterior *uncertainty* is therefore
only available for the core totals in report.json, not the sub-regions.

Usage (from bayes_opt/, analysis env):
    python scripts/inventory_comparison.py
    python scripts/inventory_comparison.py --bundles m3t=runs/inv_m3t_6flight \\
        edgar=runs/inv_edgar_6flight epa=runs/inv_epa_6flight \\
        m3t_ref=runs/legtest_legoffset_6flight --reference m3t
Outputs go to figures/inventory_comparison/ (tables as .csv, plots as .png),
and a plain-text summary is printed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # bayes_opt/ -> halo_oe
sys.path.insert(0, HERE)                    # scripts/  -> sibling diagnostics

import halo_oe  # noqa: F401  (puts goe/adapters on the path)
import netCDF4
from adapters.gridded_state import Grid, _haversine_km
from goe.config import Config
from halo_oe.background import detect_legs, _load_receptor_time
from halo_oe.flux import cell_areas_m2

import dipole_diagnostic as D          # bin_residuals / find_clusters (§9)
import joint_correlation_sweep as J    # pairwise_haversine / spatial_kernel (§24)

DEFAULT_BUNDLES = {
    "m3t": "runs/inv_m3t_6flight",
    "edgar": "runs/inv_edgar_6flight",
    "epa": "runs/inv_epa_6flight",
    "m3t_ref": "runs/legtest_legoffset_6flight",
}
FLIGHT_DATA_DIR = "/scratch/scrowel3_lab/halo-nyc/flight_data"
OUT_DIR = "figures/inventory_comparison"

# umol/s -> Gg CH4/yr  (report.json totals are prior-units x m^2 = umol/s)
UMOL_S_TO_GG_YR = 1e-6 * 16.04 * 3.15576e7 / 1e9
REGIONS = {
    "core": None,                                  # every active cell
    "nyc_box": (40.4, 41.1, -74.3, -73.5),         # lat_min, lat_max, lon_min, lon_max
}
CLUSTER_RADIUS_KM = 5.0      # natural_gas correlation length, as in §9
LEG_Z_THRESHOLD = 3.0


# --------------------------------------------------------------------------- io
class Bundle:
    """Light-weight view of a saved inversion (no factors.npz)."""

    def __init__(self, name: str, path: str):
        self.name, self.path = name, path
        with open(os.path.join(path, "layout.json")) as f:
            layout = json.load(f)
        self.inventory = layout["inventory"]
        self.flight_ids = layout["flight_ids"]
        with open(os.path.join(path, "report.json")) as f:
            self.report = json.load(f)
        self.diagnostics = self.report.pop("diagnostics", {})
        self.cfg = Config(os.path.join(path, "config.ini"))

        with netCDF4.Dataset(os.path.join(path, "fields.nc")) as ds:
            self.grid = Grid(np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:]))
            self.active = np.asarray(ds["active"][:])
            self.group_prior = {v[len("groupprior_"):]: np.ma.filled(ds[v][:], 0.0).astype(float)
                                for v in ds.variables if v.startswith("groupprior_")}
            R = {v: np.ma.filled(ds[v][:], np.nan) for v in ds.variables
                 if v.startswith("receptor") or v in
                 ("enhancement", "modeled", "prior_modeled", "outlier_flag")}
        self.receptors = R
        self.categories = [c for c in self.report["names"] if c != "total"]

        glat, glon = np.meshgrid(self.grid.lat, self.grid.lon, indexing="ij")
        self.alat = glat.reshape(-1)[self.active]
        self.alon = glon.reshape(-1)[self.active]
        self.area = cell_areas_m2(self.grid).reshape(-1)[self.active]

        # posterior scale factor per category, on active cells
        self.scale = {}
        with netCDF4.Dataset(os.path.join(path, "posterior.nc")) as ds:
            for c in self.categories:
                if c in ds.variables:
                    self.scale[c] = np.ma.filled(ds[c][:], np.nan).reshape(-1)[self.active].astype(float)

    # receptor helpers
    @property
    def resid(self):
        return self.receptors["enhancement"] - self.receptors["modeled"]

    @property
    def prior_resid(self):
        return self.receptors["enhancement"] - self.receptors["prior_modeled"]

    @property
    def good(self):
        flag = self.receptors.get("outlier_flag")
        flag = np.zeros(self.resid.size, bool) if flag is None else np.nan_to_num(flag).astype(bool)
        return ~flag & np.isfinite(self.resid)

    def flight_mask(self, fid):
        return self.receptors["receptor_flight"].astype(int) == self.flight_ids.index(fid)

    def total_density(self):
        return sum(self.group_prior.values())


def load_bundles(spec: dict[str, str]) -> dict[str, Bundle]:
    out = {}
    for name, path in spec.items():
        if not os.path.exists(os.path.join(path, "posterior.nc")) or \
           not os.path.exists(os.path.join(path, "report.json")):
            print(f"[skip] {name}: no finished bundle at {path}")
            continue
        out[name] = Bundle(name, path)
        print(f"[load] {name:8s} inventory={out[name].inventory:6s} {path}")
    return out


def check_receptors_aligned(bundles: dict[str, Bundle]) -> bool:
    names = list(bundles)
    a = bundles[names[0]].receptors
    for n in names[1:]:
        b = bundles[n].receptors
        if a["receptor_lat"].size != b["receptor_lat"].size or \
           not (np.allclose(a["receptor_lat"], b["receptor_lat"]) and
                np.allclose(a["receptor_lon"], b["receptor_lon"]) and
                np.array_equal(a["receptor_flight"], b["receptor_flight"])):
            print(f"[warn] receptors of {n} do not line up with {names[0]} -- "
                  f"receptor-level cross-inventory comparisons disabled")
            return False
    # the observation and background should be identical across priors (the
    # background fit masks on domain sensitivity, which is prior-independent)
    for n in names[1:]:
        d = np.nanmax(np.abs(bundles[n].receptors["enhancement"] - a["enhancement"]))
        if d > 1e-9:
            print(f"[note] enhancement z differs between {names[0]} and {n} "
                  f"(max |dz| = {d:.2e} ppm) -- background fit is prior-dependent here")
    return True


# ------------------------------------------------------------------- 1. totals
def totals_table(bundles):
    rows = []
    for b in bundles.values():
        rep = b.report
        for i, c in enumerate(rep["names"]):
            rows.append(dict(bundle=b.name, inventory=b.inventory, category=c,
                             prior=rep["prior"][i] * UMOL_S_TO_GG_YR,
                             posterior=rep["posterior"][i] * UMOL_S_TO_GG_YR,
                             post_sd=rep["posterior_stddev"][i] * UMOL_S_TO_GG_YR,
                             scale=rep["scale_factor"][i]))
    return rows


def print_totals(rows, bundles):
    print("\n=== 1. Core-domain totals (Gg CH4/yr; buffer excluded) ===")
    print(f"{'bundle':>8} {'category':>12} {'prior':>8} {'posterior':>10} {'±1σ':>7} {'scale':>6}")
    for r in rows:
        print(f"{r['bundle']:>8} {r['category']:>12} {r['prior']:8.1f} {r['posterior']:10.1f} "
              f"{r['post_sd']:7.1f} {r['scale']:6.3f}")
    print(f"\n{'bundle':>8} {'red_chi2':>9} {'DOFS':>7} {'n_obs':>6} {'n_outl':>6}")
    for b in bundles.values():
        d = b.diagnostics
        print(f"{b.name:>8} {d.get('reduced_chi_square', np.nan):9.3f} "
              f"{d.get('degrees_of_freedom', np.nan):7.2f} {int(d.get('n_obs_used', -1)):6d} "
              f"{int(d.get('n_outliers', -1)):6d}")
    tot = {r["bundle"]: r for r in rows if r["category"] == "total"}
    if len(tot) > 1:
        pri = np.array([t["prior"] for t in tot.values()])
        post = np.array([t["posterior"] for t in tot.values()])
        print(f"\nspread of core TOTAL across bundles: prior {pri.min():.0f}–{pri.max():.0f} "
              f"(range {np.ptp(pri):.0f}), posterior {post.min():.0f}–{post.max():.0f} "
              f"(range {np.ptp(post):.0f}) Gg/yr")
        print("  posterior range < prior range => the data pull the priors together; "
              "~equal => the total is prior-driven")


def plot_totals(rows, bundles, path):
    cats = []
    for r in rows:
        if r["category"] not in cats:
            cats.append(r["category"])
    names = list(bundles)
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5), constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[len(cats) - 1, 1.3]))
    for ax, subset in zip(axes, ([c for c in cats if c != "total"], ["total"])):
        x = np.arange(len(subset))
        w = 0.8 / len(names)
        for k, n in enumerate(names):
            pr = [next((r["prior"] for r in rows if r["bundle"] == n and r["category"] == c), np.nan)
                  for c in subset]
            po = [next((r["posterior"] for r in rows if r["bundle"] == n and r["category"] == c), np.nan)
                  for c in subset]
            sd = [next((r["post_sd"] for r in rows if r["bundle"] == n and r["category"] == c), np.nan)
                  for c in subset]
            xs = x - 0.4 + w * (k + 0.5)
            ax.bar(xs, po, width=w * 0.9, yerr=sd, capsize=3, color=f"C{k}", label=f"{n} posterior")
            ax.scatter(xs, pr, marker="_", s=400, color="k", zorder=3,
                       label="prior" if k == 0 else None)
        ax.set_xticks(x)
        ax.set_xticklabels(subset, rotation=25, ha="right")
        ax.set_ylabel("Gg CH4 / yr")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Core-domain posterior by category (bars ±1σ), prior = black tick")
    axes[1].set_title("Core total")
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ------------------------------------------------------------------ 2. regions
def region_totals(bundles):
    print("\n=== 2. Regional totals from saved fields (Gg CH4/yr, posterior MEAN only) ===")
    rows = []
    for b in bundles.values():
        for reg, bb in REGIONS.items():
            m = np.ones(b.alat.size, bool) if bb is None else \
                (b.alat >= bb[0]) & (b.alat <= bb[1]) & (b.alon >= bb[2]) & (b.alon <= bb[3])
            pri_t = post_t = 0.0
            for c in b.categories:
                dens = b.group_prior.get(c)
                if dens is None or c not in b.scale:
                    continue
                pri = np.sum(dens[m] * b.area[m]) * UMOL_S_TO_GG_YR
                post = np.nansum(b.scale[c][m] * dens[m] * b.area[m]) * UMOL_S_TO_GG_YR
                rows.append(dict(bundle=b.name, region=reg, category=c, prior=pri, posterior=post))
                pri_t += pri
                post_t += post
            rows.append(dict(bundle=b.name, region=reg, category="total", prior=pri_t, posterior=post_t))
        # cross-check the core recomputation against report.json
        core_rep = b.report["prior"][b.report["names"].index("total")] * UMOL_S_TO_GG_YR
        core_post = b.report["posterior"][b.report["names"].index("total")] * UMOL_S_TO_GG_YR
        mine = next(r for r in rows if r["bundle"] == b.name and r["region"] == "core"
                    and r["category"] == "total")
        ok = np.isclose(mine["prior"], core_rep, rtol=1e-3) and np.isclose(mine["posterior"], core_post, rtol=1e-3)
        print(f"  [{'ok' if ok else 'MISMATCH'}] {b.name}: recomputed core prior/post "
              f"{mine['prior']:.1f}/{mine['posterior']:.1f} vs report {core_rep:.1f}/{core_post:.1f}")
    print(f"\n{'bundle':>8} {'region':>8} {'prior':>8} {'posterior':>10} {'post/prior':>10}")
    for r in rows:
        if r["category"] == "total":
            print(f"{r['bundle']:>8} {r['region']:>8} {r['prior']:8.1f} {r['posterior']:10.1f} "
                  f"{r['posterior'] / r['prior'] if r['prior'] else np.nan:10.3f}")
    return rows


# ---------------------------------------------------------------- 3. residuals
def residual_stats(bundles, aligned, ref):
    print("\n=== 3. Per-flight posterior residuals (ppm) ===")
    names = list(bundles)
    fids = bundles[names[0]].flight_ids
    rows = []
    print(f"{'flight':>12} " + " ".join(f"{n + ' bias':>12} {n + ' rms':>11}" for n in names))
    for fid in fids:
        line = f"{fid:>12} "
        for n in names:
            b = bundles[n]
            m = b.flight_mask(fid) & b.good
            r = b.resid[m]
            rp = b.prior_resid[m]
            rows.append(dict(bundle=n, flight=fid, n=int(m.sum()), bias=float(np.mean(r)),
                             rms=float(np.sqrt(np.mean(r ** 2))),
                             prior_rms=float(np.sqrt(np.nanmean(rp ** 2)))))
            line += f"{np.mean(r):+12.4f} {np.sqrt(np.mean(r ** 2)):11.4f} "
        print(line)

    if aligned and ref in bundles and len(names) > 1:
        print(f"\nCorrelation of each flight's posterior residual pattern with the '{ref}' run")
        print("  (r ~ 1 => residual structure does not depend on the prior inventory)")
        print(f"{'flight':>12} " + " ".join(f"{n:>9}" for n in names if n != ref))
        rb = bundles[ref]
        for fid in fids:
            line = f"{fid:>12} "
            for n in names:
                if n == ref:
                    continue
                b = bundles[n]
                m = b.flight_mask(fid) & b.good & rb.good
                r = np.corrcoef(rb.resid[m], b.resid[m])[0, 1]
                line += f"{r:9.3f} "
                next(x for x in rows if x["bundle"] == n and x["flight"] == fid)[f"r_vs_{ref}"] = r
            print(line)
    return rows


def plot_residual_maps(bundles, path):
    names = list(bundles)
    fids = bundles[names[0]].flight_ids
    fig, axes = plt.subplots(len(fids), len(names), figsize=(4.2 * len(names), 3.6 * len(fids)),
                             squeeze=False, constrained_layout=True)
    for i, fid in enumerate(fids):
        vals = np.concatenate([bundles[n].resid[bundles[n].flight_mask(fid) & bundles[n].good]
                               for n in names])
        vlim = np.nanpercentile(np.abs(vals), 98)
        for j, n in enumerate(names):
            b = bundles[n]
            m = b.flight_mask(fid) & b.good
            ax = axes[i, j]
            sc = ax.scatter(b.receptors["receptor_lon"][m], b.receptors["receptor_lat"][m],
                            c=b.resid[m], s=5, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
            ax.set_title(f"{fid} — {n}", fontsize=9)
            ax.tick_params(labelsize=7)
        fig.colorbar(sc, ax=axes[i, -1], shrink=0.8, label="z − Hx̂ (ppm)")
    fig.suptitle("Posterior residual by flight (rows) and prior inventory (columns); "
                 "shared colour scale per row")
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------- 4. legs
def leg_tests(bundles, aligned):
    print(f"\n=== 4. Leg-mean z-test (§24), prior innovation -> posterior ===")
    names = list(bundles)
    b0 = bundles[names[0]]
    rows = []
    for fid in b0.flight_ids:
        fm = b0.flight_mask(fid)
        lat_f = b0.receptors["receptor_lat"][fm]
        lon_f = b0.receptors["receptor_lon"][fm]
        try:
            t_f = _load_receptor_time(fid, FLIGHT_DATA_DIR, lat_f, lon_f)
        except Exception as e:   # noqa: BLE001 -- report and keep going
            print(f"  [skip] {fid}: cannot load receptor times ({e})")
            continue
        for n in names:
            b = bundles[n]
            if not aligned and n != names[0]:
                continue
            cfg = b.cfg
            mdm = cfg.get_float("observations", "mdm_stddev", default=0.025)
            meas = cfg.get_float("observations", "measurement_stddev", default=0.01)
            L = cfg.get_float("observations", "mdm_correlation_length_km", default=1.5)
            bm = b.flight_mask(fid)
            good = b.good[bm]
            lat, lon, t = lat_f[good], lon_f[good], t_f[good]
            post, prior = b.resid[bm][good], b.prior_resid[bm][good]
            o = np.argsort(t)
            lat, lon, t, post, prior = (a[o] for a in (lat, lon, t, post, prior))
            legs = detect_legs(lat, lon, t,
                               gap_seconds=cfg.get_float("background", "leg_gap_seconds", default=8.0),
                               min_leg_size=int(cfg.get_float("background", "leg_min_size", default=10)),
                               axis_deg=cfg.get_float("background", "leg_axis_deg", default=45.0))
            for lid in np.unique(legs):
                m = legs == lid
                k = int(m.sum())
                if k < 3:
                    continue
                Rl = J.spatial_kernel(J.pairwise_haversine(lat[m], lon[m]), mdm, L) + meas ** 2 * np.eye(k)
                sd = np.sqrt(np.ones(k) @ Rl @ np.ones(k)) / k
                rows.append(dict(bundle=n, flight=fid, leg=int(lid), n=k,
                                 prior_z=float(np.mean(prior[m]) / sd),
                                 post_z=float(np.mean(post[m]) / sd)))
    print(f"{'bundle':>8} {'#|prior_z|>3':>13} {'#|post_z|>3':>12} {'#worse after fit':>17}")
    for n in names:
        rr = [r for r in rows if r["bundle"] == n]
        if not rr:
            continue
        npz = sum(abs(r["prior_z"]) > LEG_Z_THRESHOLD for r in rr)
        nqz = sum(abs(r["post_z"]) > LEG_Z_THRESHOLD for r in rr)
        nworse = sum(abs(r["post_z"]) > abs(r["prior_z"]) and abs(r["post_z"]) > LEG_Z_THRESHOLD for r in rr)
        print(f"{n:>8} {npz:13d} {nqz:12d} {nworse:17d}   (of {len(rr)} legs)")
    # side-by-side for legs significant in any bundle
    keys = sorted({(r["flight"], r["leg"]) for r in rows if abs(r["post_z"]) > LEG_Z_THRESHOLD})
    if keys:
        print(f"\nlegs with |post_z| > {LEG_Z_THRESHOLD} in any bundle (post_z per bundle):")
        print(f"{'flight':>12} {'leg':>4} " + " ".join(f"{n:>9}" for n in names))
        for fid, lid in keys:
            vals = []
            for n in names:
                r = next((r for r in rows if r["bundle"] == n and r["flight"] == fid and r["leg"] == lid), None)
                vals.append(f"{r['post_z']:+9.2f}" if r else f"{'—':>9}")
            print(f"{fid:>12} {lid:>4} " + " ".join(vals))
    return rows


# ----------------------------------------------------------------- 5. clusters
def cluster_check(bundles, ref, aligned):
    print(f"\n=== 5. Residual clusters (detected on '{ref}') vs. each inventory's prior ===")
    rb = bundles[ref]
    names = list(bundles)
    # domain-typical density per bundle, to put "near-cluster" density in context
    dens_ref = {n: np.median(bundles[n].total_density()[bundles[n].total_density() > 0])
                for n in names}
    rows = []
    for fid in rb.flight_ids:
        m = rb.flight_mask(fid) & rb.good
        rl, ro, rs = rb.receptors["receptor_lat"][m], rb.receptors["receptor_lon"][m], rb.resid[m]
        mad = 1.4826 * np.median(np.abs(rs - np.median(rs)))
        mean, _, lat_c, lon_c = D.bin_residuals(rl, ro, rs)
        clusters = D.find_clusters(mean, lat_c, lon_c, mad)[:4]
        for ci, c in enumerate(clusters):
            clat, clon = c["centroid_lat"], c["centroid_lon"]
            span = max(c["lat_span_km"], c["lon_span_km"])
            rec_radius = max(CLUSTER_RADIUS_KM, 0.5 * span)
            row = dict(flight=fid, cluster=ci, lat=clat, lon=clon, sign=int(c["sign"]),
                       span_km=span, peak_ref=c["peak"])
            for n in names:
                b = bundles[n]
                near = _haversine_km(b.alat, b.alon, clat, clon) <= CLUSTER_RADIUS_KM
                td = b.total_density()
                row[f"{n}_density"] = float(td[near].mean()) if near.any() else np.nan
                row[f"{n}_density_rel"] = row[f"{n}_density"] / dens_ref[n]
                row[f"{n}_zero_mass"] = bool(near.any() and np.all(td[near] == 0))
                if aligned or n == ref:
                    fm = b.flight_mask(fid) & b.good
                    rr = _haversine_km(b.receptors["receptor_lat"][fm], b.receptors["receptor_lon"][fm],
                                       clat, clon) <= rec_radius
                    row[f"{n}_resid"] = float(np.mean(b.resid[fm][rr])) if rr.any() else np.nan
                    row["n_rec"] = int(rr.sum())
            rows.append(row)
    print("density = mean total prior flux density within "
          f"{CLUSTER_RADIUS_KM:.0f} km, relative to that inventory's median non-zero cell; "
          "resid = mean posterior residual (ppm) of receptors within max(5 km, span/2)")
    hdr = f"{'flight':>12} {'cl':>2} {'lat':>7} {'lon':>8} {'sgn':>3} {'span':>5} "
    hdr += " ".join(f"{n + ' dens':>11}" for n in names) + " " + \
        " ".join(f"{n + ' res':>10}" for n in names)
    print(hdr)
    for r in rows:
        line = (f"{r['flight']:>12} {r['cluster']:>2} {r['lat']:7.3f} {r['lon']:8.3f} "
                f"{'+' if r['sign'] > 0 else '-':>3} {r['span_km']:5.0f} ")
        line += " ".join(("       ZERO" if r[f"{n}_zero_mass"] else f"{r[f'{n}_density_rel']:11.2f}")
                         for n in names) + " "
        line += " ".join(f"{r.get(f'{n}_resid', np.nan):+10.4f}" for n in names)
        print(line)
    return rows


def plot_cluster_priors(bundles, clusters, path, pad=0.3):
    if not clusters:
        return
    names = list(bundles)
    sel = clusters[:8]
    fig, axes = plt.subplots(len(sel), len(names), figsize=(3.6 * len(names), 3.3 * len(sel)),
                             squeeze=False, constrained_layout=True)
    for i, c in enumerate(sel):
        for j, n in enumerate(names):
            b = bundles[n]
            m = (np.abs(b.alat - c["lat"]) < pad) & (np.abs(b.alon - c["lon"]) < pad)
            td = b.total_density()[m]
            ax = axes[i, j]
            sc = ax.scatter(b.alon[m], b.alat[m], c=np.log10(np.maximum(td, 1e-4)), s=4,
                            cmap="viridis", vmin=-3, vmax=1)
            ax.scatter([c["lon"]], [c["lat"]], marker="x", color="r", s=60)
            ax.add_patch(plt.Circle((c["lon"], c["lat"]), CLUSTER_RADIUS_KM / 111.0,
                                    fill=False, color="r", lw=1))
            ax.set_title(f"{c['flight']} cl{c['cluster']} — {n}", fontsize=8)
            ax.tick_params(labelsize=6)
        fig.colorbar(sc, ax=axes[i, -1], shrink=0.8, label="log10 prior density")
    fig.suptitle("Total prior flux density around each residual cluster (x = centroid, circle = 5 km)")
    fig.savefig(path, dpi=100)
    plt.close(fig)


# -------------------------------------------------------------------- driver
def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bundles", nargs="*", default=None, metavar="NAME=PATH",
                   help="bundles to compare (default: m3t/edgar/epa inversion runs + m3t_ref)")
    p.add_argument("--reference", default=None,
                   help="bundle used for cluster detection and residual correlation "
                        "(default: m3t if present, else the first bundle)")
    p.add_argument("--out", default=OUT_DIR)
    a = p.parse_args()

    spec = DEFAULT_BUNDLES if a.bundles is None else dict(s.split("=", 1) for s in a.bundles)
    bundles = load_bundles(spec)
    if not bundles:
        sys.exit("no finished bundles to compare")
    ref = a.reference or ("m3t" if "m3t" in bundles else next(iter(bundles)))
    if ref not in bundles:
        sys.exit(f"reference bundle {ref!r} not loaded")
    os.makedirs(a.out, exist_ok=True)
    aligned = check_receptors_aligned(bundles)

    tot = totals_table(bundles)
    print_totals(tot, bundles)
    plot_totals(tot, bundles, os.path.join(a.out, "totals.png"))
    write_csv(tot, os.path.join(a.out, "totals.csv"))

    write_csv(region_totals(bundles), os.path.join(a.out, "region_totals.csv"))

    write_csv(residual_stats(bundles, aligned, ref), os.path.join(a.out, "residual_stats.csv"))
    plot_residual_maps(bundles, os.path.join(a.out, "residual_maps.png"))

    write_csv(leg_tests(bundles, aligned), os.path.join(a.out, "leg_tests.csv"))

    clusters = cluster_check(bundles, ref, aligned)
    write_csv(clusters, os.path.join(a.out, "clusters.csv"))
    plot_cluster_priors(bundles, clusters, os.path.join(a.out, "cluster_priors.png"))

    print(f"\noutputs -> {a.out}/ (totals, region_totals, residual_stats, leg_tests, clusters "
          f".csv; totals, residual_maps, cluster_priors .png)")


if __name__ == "__main__":
    main()
