"""Regenerate every presentation figure and table.

    python make_all.py [--outdir DIR] [--variant reference|m6]

Runs each make_*.py in this folder in turn with the same --outdir
(default: presentations/scripts/output). Stops at the first failure.
"""
import subprocess
import sys
from pathlib import Path

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common
from _common import outdir_from_args

SCRIPTS = ["make_fig0_flowcharts.py", "make_fig1_flux_scale_factors.py", "make_fig2_residual_maps.py",
           "make_fig3_background_leg_offsets.py", "make_fig4_transport_sensitivity.py",
           "make_fig5_water_exclusion.py", "make_fig6_point_sources.py",
           "make_fig8_prior_sensitivity.py", "make_fig9_tower_evaluation.py", "make_fig10_synthesis.py",
           "make_fig_prior_maps.py", "make_table_prior_inventories.py",
           "make_table1.py"]
# figures whose content depends on the inversion (re-made for --variant m6)
VARIANT_SCRIPTS = ["make_fig0_flowcharts.py", "make_fig1_flux_scale_factors.py", "make_fig2_residual_maps.py",
                   "make_fig3_background_leg_offsets.py", "make_fig5_water_exclusion.py",
                   "make_fig8_prior_sensitivity.py"]


def main():
    out = outdir_from_args(__doc__)
    here = Path(__file__).resolve().parent
    for s in SCRIPTS:
        if _common.variant() != "reference" and s not in VARIANT_SCRIPTS:
            continue                       # figure does not depend on the inversion variant
        print(f"--- {s}")
        subprocess.run([sys.executable, str(here / s), "--outdir", str(out), "--variant", _common.variant()],
                       check=True, cwd=here)


if __name__ == "__main__":
    main()
