"""Tests for the HALO component-wise observation-error covariance.

Checks the local km projection, that R combines an independent measurement
diagonal with a correlated model-data-mismatch term, and that the diagonal /
correlated branches are selected by config. Synthetic; no real files.

Run:  python tests/test_obs_error.py   (from bayes_opt/)
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import halo_oe  # noqa: F401,E402

from goe.covariance import DiagonalCovariance, SparseCovariance  # noqa: E402
from halo_oe.obs_error import (receptors_to_km, build_obs_error_covariance, leg_covariance,  # noqa: E402
                               leg_terms_enabled)


class _Cfg:
    def __init__(self, d):
        self._d = d
    def get(self, s, k, default=None):
        return self._d.get((s, k), default)
    def get_float(self, s, k, default=None):
        v = self._d.get((s, k), default)
        return None if v is None else float(v)


def test_receptors_to_km():
    lat = np.array([40.0, 40.1, 40.0])
    lon = np.array([-74.0, -74.0, -73.9])
    xy = receptors_to_km(lat, lon)
    assert xy.shape == (3, 2)
    # 0.1 deg latitude ~ 11.1 km north
    assert abs(xy[1, 1] - xy[0, 1] - 11.1) < 0.3
    # 0.1 deg lon at ~40N ~ 8.5 km east
    assert abs(xy[2, 0] - xy[0, 0] - 8.5) < 0.5


def test_components_correlated_R():
    rng = np.random.default_rng(80)
    n = 60
    lat = 40.6 + 0.2 * rng.random(n)
    lon = -74.0 + 0.2 * rng.random(n)
    cfg = _Cfg({("observations", "measurement_stddev"): 0.01,
                ("observations", "mdm_stddev"): 0.02,
                ("observations", "mdm_correlation_length_km"): 8.0,
                ("observations", "error_inflation"): 1.0})
    R = build_obs_error_covariance(lat, lon, cfg)
    assert isinstance(R, SparseCovariance)
    d = np.diag(R.to_dense())
    # diagonal = measurement var + mdm var
    assert np.allclose(d, 0.01**2 + 0.02**2)
    # off-diagonal correlations are present (nearby receptors)
    assert R.to_dense().sum() > d.sum()
    x = rng.standard_normal(n)
    assert np.allclose(R.matvec(R.solve(x)), x, atol=1e-7)


def test_components_zero_correlation_is_diagonal():
    lat = np.linspace(40.6, 40.9, 20); lon = np.linspace(-74.1, -73.8, 20)
    cfg = _Cfg({("observations", "measurement_stddev"): 0.01,
                ("observations", "mdm_stddev"): 0.02,
                ("observations", "mdm_correlation_length_km"): 0.0,
                ("observations", "error_inflation"): 1.0})
    R = build_obs_error_covariance(lat, lon, cfg)
    assert isinstance(R, DiagonalCovariance)
    assert np.allclose(R.variances, 0.01**2 + 0.02**2)


def test_explicit_measurement_variance_and_inflation():
    lat = np.linspace(40.6, 40.9, 15); lon = np.linspace(-74.1, -73.8, 15)
    meas = np.full(15, 0.015**2)
    cfg = _Cfg({("observations", "mdm_stddev"): 0.0,
                ("observations", "mdm_correlation_length_km"): 0.0,
                ("observations", "error_inflation"): 4.0})
    R = build_obs_error_covariance(lat, lon, cfg, measurement_variance=meas)
    assert isinstance(R, DiagonalCovariance)
    assert np.allclose(R.variances, 4.0 * meas)   # inflation applied


def _leg_cfg(**kw):
    d = {("observations", "measurement_stddev"): 0.005, ("observations", "mdm_stddev"): 0.02,
         ("observations", "mdm_correlation_length_km"): 8.0, ("observations", "error_inflation"): 1.0}
    d.update({("observations", k): v for k, v in kw.items()})
    return _Cfg(d)


def _track(n=60, n_legs=4):
    lat = np.linspace(40.6, 40.9, n); lon = np.linspace(-74.1, -73.8, n)
    leg = np.repeat(np.arange(n_legs), n // n_legs)
    t = np.arange(n) * 30.0
    return lat, lon, leg, t


def test_leg_term_adds_shared_offset_within_leg_only():
    lat, lon, leg, t = _track()
    base = build_obs_error_covariance(lat, lon, _leg_cfg()).to_dense()
    cfg = _leg_cfg(leg_offset_stddev=0.013)
    assert leg_terms_enabled(cfg) and not leg_terms_enabled(_leg_cfg())
    R = build_obs_error_covariance(lat, lon, cfg, leg_id=leg, leg_time=t).to_dense()
    same = leg[:, None] == leg[None, :]
    assert np.allclose((R - base)[same], 0.013 ** 2)
    assert np.allclose((R - base)[~same], 0.0)
    assert np.all(np.linalg.eigvalsh(R) > 0)


def test_leg_drift_correlates_legs_in_time():
    lat, lon, leg, t = _track()
    L = leg_covariance(leg, t, jump_stddev=0.0, drift_stddev=0.03, drift_time_s=600.0).toarray()
    tm = np.array([t[leg == k].mean() for k in range(4)])
    for a in range(4):
        for b in range(4):
            i, j = np.flatnonzero(leg == a)[0], np.flatnonzero(leg == b)[0]
            assert np.isclose(L[i, j], 0.03 ** 2 * np.exp(-abs(tm[a] - tm[b]) / 600.0))


def test_leg_term_requires_legs():
    lat, lon, _, _ = _track()
    try:
        build_obs_error_covariance(lat, lon, _leg_cfg(leg_offset_stddev=0.01))
    except ValueError:
        return
    raise AssertionError("missing leg ids should raise")


def test_leg_term_in_R_equals_leg_offsets_in_state():
    """Marginalising the leg offsets in R gives the same flux posterior as solving them."""
    rng = np.random.default_rng(3)
    lat, lon, leg, t = _track()
    n, nx, sl = lat.size, 5, 0.013
    H = rng.standard_normal((n, nx)); Sa = np.diag(rng.uniform(0.5, 2, nx)); d = rng.standard_normal(n) * 0.03
    R0 = build_obs_error_covariance(lat, lon, _leg_cfg()).to_dense()
    R1 = build_obs_error_covariance(lat, lon, _leg_cfg(leg_offset_stddev=sl), leg_id=leg, leg_time=t).to_dense()
    x_R = Sa @ H.T @ np.linalg.solve(H @ Sa @ H.T + R1, d)
    B = (leg[:, None] == np.unique(leg)[None, :]).astype(float)
    Ha = np.hstack([H, B]); Sa_a = np.diag(np.r_[np.diag(Sa), np.full(B.shape[1], sl ** 2)])
    x_state = (Sa_a @ Ha.T @ np.linalg.solve(Ha @ Sa_a @ Ha.T + R0, d))[:nx]
    assert np.allclose(x_R, x_state)


def test_leg_term_with_inflation_and_diagonal_base():
    lat, lon, leg, t = _track()
    cfg = _leg_cfg(leg_offset_stddev=0.01, mdm_correlation_length_km=0.0, error_inflation=2.0)
    R = build_obs_error_covariance(lat, lon, cfg, leg_id=leg, leg_time=t).to_dense()
    same = leg[:, None] == leg[None, :]
    assert np.allclose(np.diag(R), 2.0 * (0.005 ** 2 + 0.02 ** 2 + 0.01 ** 2))
    assert np.allclose(R[same & ~np.eye(lat.size, dtype=bool)], 2.0 * 0.01 ** 2)


def _run_all():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn(); print(f"  ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed.")


if __name__ == "__main__":
    _run_all()
