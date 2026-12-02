#!/usr/bin/env python3
"""Add the background-defining receptors to existing bundles' fields.nc.

New runs save them automatically (halo_oe.io_bundle.write_background_details). For
older bundles this re-runs the pipeline's own halo_oe.background.receptor_background per
flight from the bundle's fields.nc (receptor lat/lon/obs), its config.ini and the domain
sensitivity (Jacobian row sums over the core; read from --sensitivity, the cache written
by scripts/halo_background_points.py, or computed by streaming the Jacobians), and only
writes if the result reproduces the saved receptor_background to < 1e-9 ppm.

Run from bayes_opt/:
  python scripts/backfill_background_details.py runs/inv_m3t_6flight [more bundles ...]
      [--sensitivity runs/inv_m3t_6flight/domain_sensitivity.npz]
"""
import argparse
import os
import sys

import numpy as np
import netCDF4

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402
from goe.config import Config  # noqa: E402
from halo_oe.background import receptor_background  # noqa: E402
from halo_oe.io_bundle import write_background_details  # noqa: E402
from halo_oe.posthoc import BundleView  # noqa: E402

JAC_DIR = "/scratch/scrowel3_lab/halo-nyc/stilt/harvard_jacobians"
FDD = "/scratch/scrowel3_lab/halo-nyc/flight_data"


class _Receptors:
    """The attributes receptor_background reads from a JacobianFile."""

    def __init__(self, lat, lon, obs):
        self.receptor_lat, self.receptor_lon, self.receptor_obs = lat, lon, obs
        self.n_receptors = lat.size


def sensitivity_for(v, cache):
    if cache and os.path.exists(cache):
        z = np.load(cache)
        if all(f in z.files for f in v.flight_ids):
            return {f: z[f] for f in v.flight_ids}
    from adapters.jacobian_operator import JacobianFile
    out = {}
    for fid in v.flight_ids:
        jf = JacobianFile(f"{JAC_DIR}/{fid}.nc")
        out[fid] = jf.receptor_column_sums(v.active, row_chunk=16)["uniform"]["inside"]
        jf.close()
    if cache:
        np.savez(cache, **out)
    return out


def backfill(bundle, cache):
    v = BundleView(bundle)
    cfg = Config(os.path.join(bundle, "config.ini"))
    cfg.apply_overrides([f"background.flight_data_dir={FDD}"])     # older configs carry stale paths
    sens = sensitivity_for(v, cache)
    r = v.receptors
    details, worst = [], 0.0
    for i, fid in enumerate(v.flight_ids):
        m = v.flight == i
        rec = _Receptors(r["receptor_lat"][m], r["receptor_lon"][m], r["receptor_obs"][m])
        if sens[fid].size != rec.n_receptors:
            raise ValueError(f"{bundle} {fid}: sensitivity has {sens[fid].size} receptors, bundle {rec.n_receptors}")
        d = {}
        bg, _ = receptor_background(rec, cfg, domain_sensitivity=sens[fid], fid=fid, details=d)
        worst = max(worst, float(np.abs(bg - r["receptor_background"][m]).max()))
        details.append(d)
    if worst > 1e-9:
        print(f"  SKIP {bundle}: recomputed background differs from saved by {worst:.2e} ppm")
        return False
    with netCDF4.Dataset(os.path.join(bundle, "fields.nc"), "a") as ds:
        write_background_details(ds, details)
    print(f"  {bundle}: background reproduced to {worst:.1e} ppm; wrote receptor_domain_sensitivity, "
          f"receptor_bg_eligible, receptor_bg_envelope, receptor_leg_id, bg_plane_coeffs, bg_plane_center")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundles", nargs="+")
    ap.add_argument("--sensitivity", default="runs/inv_m3t_6flight/domain_sensitivity.npz")
    a = ap.parse_args()
    for b in a.bundles:
        backfill(b, a.sensitivity)


if __name__ == "__main__":
    main()
