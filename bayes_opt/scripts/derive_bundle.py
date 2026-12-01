#!/usr/bin/env python3
"""Write a bundle re-solved from another bundle's saved factors (halo_oe.posthoc).

Examples (from bayes_opt/):
  # best-fit error model from §34.5
  python scripts/derive_bundle.py runs/inv_m3t_6flight runs/m3t_bestR_6flight \\
      --alpha 1.5 --set observations.measurement_stddev=0.005 \\
      --set observations.mdm_stddev=0.0275 --set observations.mdm_correlation_length_km=40
  # identity check: should reproduce the source bundle
  python scripts/derive_bundle.py runs/inv_m3t_6flight /tmp/identity
Then: python run_halo.py --plot-only <dst>
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401
from halo_oe.posthoc import derive_bundle

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("src"); p.add_argument("dst")
p.add_argument("--alpha", type=float, default=1.0, help="global prior-covariance scale")
p.add_argument("--set", dest="overrides", action="append", default=[],
               help="[observations] override, section.key=value (repeatable)")
p.add_argument("--exclude-legs", default=None, help="fid:leg, ... legs to drop from the fit")
a = p.parse_args()
derive_bundle(a.src, a.dst, alpha=a.alpha, overrides=a.overrides, exclude_legs=a.exclude_legs)
