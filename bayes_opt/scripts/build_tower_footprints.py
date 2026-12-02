#!/usr/bin/env python3
"""Stack the NYC tower HRRR-STILT footprints into one matrix (evaluation/, Jul-Aug 2023).

Input:  evaluation/HRRR_STILT_Footprint/<site>/<YYYYMMDDHHMM>_<lon>_<lat>_<agl>_foot.nc
        foot(time=8 back-hours, lat=200, lon=250) on a 0.01° grid (40-42 N, 75-72.5 W),
        units ppm per (µmol m⁻² s⁻¹).
Output: evaluation/tower_footprints_2023JulAug.npz with
        F     (n_receptor_hours, 50000) float32   footprint summed over the 8 back-hours
        site, time_utc (YYYYMMDDHHMM str), lat, lon (grid centres), site_lat, site_lon, agl

The file time is taken as the start of the observed hour (to be confirmed with
whoever generated the footprints). Run from bayes_opt/:
  python scripts/build_tower_footprints.py [--workers 16]
"""
import argparse
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import netCDF4

ROOT = "/scratch/scrowel3_lab/halo-nyc/evaluation"
PAT = re.compile(r"(\d{12})_([-\d.]+)_([-\d.]+)_(\d+)_foot\.nc$")


def read_one(path):
    with netCDF4.Dataset(path) as ds:
        ds.set_auto_mask(False)
        f = np.asarray(ds["foot"][:], dtype=np.float64).sum(axis=0)
    return f.astype(np.float32).ravel()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=16); a = ap.parse_args()
    files = sorted(glob.glob(f"{ROOT}/HRRR_STILT_Footprint/*/*_foot.nc"))
    meta = []
    for p in files:
        m = PAT.search(os.path.basename(p))
        meta.append((os.path.basename(os.path.dirname(p)), m.group(1), float(m.group(3)), float(m.group(2)),
                     int(m.group(4))))
    with netCDF4.Dataset(files[0]) as ds:
        lat = np.asarray(ds["lat"][:]); lon = np.asarray(ds["lon"][:])
    F = np.zeros((len(files), lat.size * lon.size), dtype=np.float32)
    with ProcessPoolExecutor(a.workers) as ex:
        for i, f in enumerate(ex.map(read_one, files, chunksize=32)):
            F[i] = f
            if i % 1000 == 0:
                print(f"  {i}/{len(files)}", flush=True)
    site, t, slat, slon, agl = map(np.array, zip(*meta))
    out = f"{ROOT}/tower_footprints_2023JulAug.npz"
    np.savez(out, F=F, site=site, time_utc=t, lat=lat, lon=lon, site_lat=slat, site_lon=slon, agl=agl)
    print(f"wrote {out}: {F.shape}, {F.nbytes / 1e9:.1f} GB; footprint sum per receptor median "
          f"{np.median(F.sum(1)):.3f}")


if __name__ == "__main__":
    main()
