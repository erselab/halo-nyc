"""Tests for halo_oe.posthoc: re-solves from saved factors must equal real runs.

Small synthetic single-flight inversions (category_fields with a spatial and a
diagonal block, correlated R, a background offset) are run through the real
pipeline and saved; the post-hoc results are then compared with *real* re-runs:

* deriving a bundle from itself reproduces it;
* a new R ([observations] overrides) equals a real run with those overrides;
* alpha (Sa scale) equals a real run with the config scaled by sqrt(alpha)
  -- i.e. the config mapping derive_bundle writes is right;
* FactorSolver: residual R G⁻¹ d, χ², totals and their σ equal the bundle's,
  and dropping receptors equals a real run with those receptors pre-masked.

Run:  python tests/test_posthoc.py   (from bayes_opt/)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import halo_oe  # noqa: F401,E402

from goe.config import Config  # noqa: E402
from halo_oe.pipeline import load_context, invert  # noqa: E402
from halo_oe.io_bundle import save_inversion  # noqa: E402
from halo_oe import posthoc as PH  # noqa: E402

try:
    import netCDF4  # noqa: F401,E402
    import h5py  # noqa: F401,E402
    from test_io_bundle import _write_jacobian, _write_emis  # noqa: E402
    HAVE_DEPS = True
except ImportError:  # pragma: no cover
    HAVE_DEPS = False


def _cfg(tmp, **obs):
    o = {"error_model": "components", "baseline": "1.9", "measurement_stddev": "0.01",
         "mdm_stddev": "0.02", "mdm_correlation_length_km": "8"}
    o.update({k: str(v) for k, v in obs.items()})
    return Config(mapping={
        "jacobian": {"dir": tmp, "flights": "f1", "in_memory": "true"},
        "domain": {"bbox": "[40.1, 40.9, -74.4, -73.6]"},
        "emissions": {"path": os.path.join(tmp, "emis.h5"), "inventory": "edgar", "compare": "edgar"},
        "background": {"method": "planar", "degree": "1", "domain_sensitivity_quantile": "1.0"},
        "observations": o,
        "offset": {"n_groups": "1", "stddev": "0.05"},
        "decomposition": {"enabled": "true", "method": "category_fields"},
        "category_groups": {"a": "cat 0", "b": "cat 1"},
        "category_uncertainty": {"default": "0.8"},
        "category_spatial": {"default": "0", "a": "25"},
        "flux": {"unit_scale": "1.0"},
    })


def _run(cfg, out, pre_mask=None):
    ctx = load_context(cfg, inventories=["edgar"])
    if pre_mask is not None:
        ctx.discontinuity_mask = np.asarray(pre_mask, bool)
    res = invert(ctx, "edgar", decompose=True, method="category_fields")
    save_inversion(out, ctx, res)
    return ctx, res


def _setup(tmp):
    _write_jacobian(os.path.join(tmp, "f1.nc"), 60, seed=3)
    _write_emis(os.path.join(tmp, "emis.h5"))


def _report(path):
    with open(os.path.join(path, "report.json")) as f:
        return json.load(f)


def _mean(path):
    return PH.npz_member(os.path.join(path, "factors.npz"), "mean.npy")


def _close_reports(a, b, rtol):
    ra, rb = _report(a), _report(b)
    assert ra["names"] == rb["names"]
    for k in ("prior", "posterior", "posterior_stddev"):
        assert np.allclose(ra[k], rb[k], rtol=rtol, atol=0), (k, ra[k], rb[k])
    for k in ("reduced_chi_square", "degrees_of_freedom", "n_obs_used"):
        assert np.isclose(ra["diagnostics"][k], rb["diagnostics"][k], rtol=rtol), \
            (k, ra["diagnostics"][k], rb["diagnostics"][k])


def test_derive_identity():
    if not HAVE_DEPS:
        print("  skip test_derive_identity (deps missing)"); return
    with tempfile.TemporaryDirectory() as tmp:
        _setup(tmp)
        src, dst = os.path.join(tmp, "src"), os.path.join(tmp, "dst")
        _run(_cfg(tmp), src)
        PH.derive_bundle(src, dst, verbose=False)
        assert np.allclose(_mean(src), _mean(dst), rtol=0, atol=1e-12)
        _close_reports(src, dst, 1e-9)
        a, b = PH.BundleView(src), PH.BundleView(dst)
        assert np.allclose(a.receptors["modeled"], b.receptors["modeled"], atol=1e-12)


def test_derive_new_R_equals_real_run():
    if not HAVE_DEPS:
        print("  skip test_derive_new_R_equals_real_run (deps missing)"); return
    with tempfile.TemporaryDirectory() as tmp:
        _setup(tmp)
        src, real, dst = (os.path.join(tmp, n) for n in ("src", "real", "dst"))
        _run(_cfg(tmp), src)
        _run(_cfg(tmp, mdm_stddev=0.035, mdm_correlation_length_km=20, measurement_stddev=0.005), real)
        PH.derive_bundle(src, dst, verbose=False, overrides=[
            "observations.mdm_stddev=0.035", "observations.mdm_correlation_length_km=20",
            "observations.measurement_stddev=0.005"])
        assert np.allclose(_mean(real), _mean(dst), rtol=0, atol=1e-9)
        _close_reports(real, dst, 1e-7)


def test_derive_alpha_equals_scaled_config():
    if not HAVE_DEPS:
        print("  skip test_derive_alpha_equals_scaled_config (deps missing)"); return
    with tempfile.TemporaryDirectory() as tmp:
        _setup(tmp)
        src, real, dst = (os.path.join(tmp, n) for n in ("src", "real", "dst"))
        _run(_cfg(tmp), src)
        PH.derive_bundle(src, dst, alpha=2.0, verbose=False)
        # the config derive_bundle wrote must reproduce it in a real run
        cfg = _cfg(tmp)
        PH._scale_config(cfg, 2.0)
        _run(cfg, real)
        assert np.allclose(_mean(real), _mean(dst), rtol=0, atol=1e-9)
        _close_reports(real, dst, 1e-7)
        written = Config(os.path.join(dst, "config.ini"))
        assert np.isclose(written.get_float("category_uncertainty", "default"), 0.8 * np.sqrt(2))
        assert np.isclose(written.get_float("offset", "stddev"), 0.05 * np.sqrt(2))


def test_factor_solver_matches_bundle_and_masked_run():
    if not HAVE_DEPS:
        print("  skip test_factor_solver_matches_bundle_and_masked_run (deps missing)"); return
    with tempfile.TemporaryDirectory() as tmp:
        _setup(tmp)
        src, real = os.path.join(tmp, "src"), os.path.join(tmp, "real")
        _run(_cfg(tmp), src)
        S = PH.FactorSolver(src)
        sol = S.solve(residuals=True)
        assert np.allclose(sol.residual, S.view.resid[S.used], atol=1e-12)
        rep = _report(src)
        assert np.isclose(sol.chi2, rep["diagnostics"]["reduced_chi_square"], rtol=1e-10)
        assert np.isclose(sol.dofs, rep["diagnostics"]["degrees_of_freedom"], rtol=1e-10)
        ag = S.aggregates(regions={"all": None}, unit_scale=1.0, cache=False)
        sol = S.solve(aggregates=ag)
        names = [n.split(":")[1] for n in ag["names"]]
        assert names == rep["names"]
        assert np.allclose(sol.mean, rep["posterior"], rtol=1e-9)
        assert np.allclose(sol.sd, rep["posterior_stddev"], rtol=1e-7)

        drop = np.zeros(S.n, bool); drop[10:25] = True
        _run(_cfg(tmp), real, pre_mask=drop)
        sub = S.solve(keep=~drop, aggregates=ag)
        rr = _report(real)
        assert np.allclose(sub.mean, rr["posterior"], rtol=1e-9)
        assert np.allclose(sub.sd, rr["posterior_stddev"], rtol=1e-7)
        assert np.isclose(sub.chi2, rr["diagnostics"]["reduced_chi_square"], rtol=1e-9)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
