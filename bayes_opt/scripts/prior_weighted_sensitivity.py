#!/usr/bin/env python3
"""Per-receptor prior-weighted domain sensitivity (cache for background_sensitivity.py).

The control background selects "domain-insensitive" receptors by the unweighted
Jacobian row sum over the core (Σ_core H_ij). This streams each flight's Jacobian once
and also stores the prior-weighted sums Σ_j H_ij f_j (f = M3T prior total flux density
regridded onto the Jacobian grid as the pipeline does), over the core and over the whole Jacobian grid (core +
buffer + outside), i.e. the prior-modeled enhancement each receptor would see.

Run from bayes_opt/:  python scripts/prior_weighted_sensitivity.py
Output: runs/inv_m3t_6flight/domain_sensitivity_weighted.npz with keys
        <fid>:uniform_core, <fid>:uniform_total, <fid>:prior_core, <fid>:prior_total
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import halo_oe  # noqa: F401,E402
from halo_oe.posthoc import BundleView  # noqa: E402
from halo_oe.emissions import category_priors_on_grid  # noqa: E402
from adapters.jacobian_operator import JacobianFile  # noqa: E402

CONTROL = "runs/inv_m3t_6flight"
JAC_DIR = "/scratch/scrowel3_lab/halo-nyc/stilt/harvard_jacobians"
OUT = f"{CONTROL}/domain_sensitivity_weighted.npz"


def main():
    v = BundleView(CONTROL)
    prior = None
    old = dict(np.load(OUT)) if os.path.exists(OUT) else {}
    for fid in v.flight_ids:
        if f"{fid}:prior_core" in old:
            continue
        jf = JacobianFile(f"{JAC_DIR}/{fid}.nc")
        if prior is None:      # prior total on the full Jacobian grid, as the pipeline regrids it
            f = category_priors_on_grid(v.cfg.get("emissions", "path"), jf.grid, sources=(v.inventory,))
            prior = sum(f.values()).reshape(-1)
            core = np.zeros(prior.size); core[v.active] = v.total_density()
            print(f"prior on Jacobian grid: core cells agree with fields.nc to "
                  f"{np.max(np.abs(prior[v.active] - core[v.active])) / np.max(np.abs(core)):.2e} (rel.)", flush=True)
        s = jf.receptor_column_sums(v.active, weights={"prior": prior}, row_chunk=16)
        jf.close()
        for w in ("uniform", "prior"):
            for where, key in (("inside", "core"), ("total", "total")):
                old[f"{fid}:{w}_{key}"] = s[w][where]
        np.savez(OUT, **old)
        print(f"{fid}: done ({len(s['prior']['inside'])} receptors)", flush=True)


if __name__ == "__main__":
    main()
