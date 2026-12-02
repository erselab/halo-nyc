"""Build the HALO observation-error covariance R from physical components.

The observation-error (model-data mismatch, MDM) budget is a sum of physically
distinct terms; lumping them into one diagonal number is what makes reduced
chi-square come out far from 1. This module assembles ``R`` from:

* **measurement error** — the HALO retrieval uncertainty, independent per
  receptor (diagonal);
* **representation + transport error** — the part the 1 km column Jacobian cannot
  resolve plus transport-model error. Adjacent 1 km receptors have heavily
  overlapping column footprints, so this term is **spatially correlated
  along-track**, not independent. Treating it as diagonal makes the inversion
  overconfident (too many effectively-independent observations).

So ``R = diag(meas_var) + MDM``, where ``MDM`` has variance ``mdm_stddev**2`` and a
compact-support correlation length over the receptor positions.

Optionally ``R`` also carries a **per-leg offset** term ``B Σ_ℓ Bᵀ`` (``B`` the
receptor-to-leg incidence matrix): an unknown offset shared by every receptor on a
survey leg, marginalised exactly instead of being pre-fitted into the background.
``Σ_ℓ = σ_J² I + σ_T² exp(−|t_k − t_m| / τ)`` combines independent jumps (σ_J,
``leg_offset_stddev``) with a slow drift correlated between legs in time (σ_T,
``leg_drift_stddev``; τ, ``leg_drift_time_min``). The M6 error model of
RESIDUAL_INVESTIGATION.md §35.2 is measurement + independent leg offsets + a 40 km
mismatch; the time-correlated form is the extension in BACKGROUND_ABLATION.md. The result is a
single :class:`goe.SparseCovariance`. The correlation structure is built with the
generic, problem-agnostic :func:`adapters.covariance_from_coordinates`; this
module only supplies the HALO specifics (receptor coordinates, which components
exist, default magnitudes). The overall scale is then a hyperparameter to tune
(see :mod:`goe.tuning`).
"""

from __future__ import annotations

import numpy as np

from adapters.covariance_builders import covariance_from_coordinates
from adapters.gridded_state import _EARTH_RADIUS_KM
from goe.covariance import DiagonalCovariance

__all__ = ["receptors_to_km", "build_obs_error_covariance", "leg_terms_enabled", "leg_covariance"]


def leg_terms_enabled(config) -> bool:
    """True when ``[observations]`` asks for a per-leg offset term in R."""
    return (config.get_float("observations", "leg_offset_stddev", default=0.0) or 0.0) > 0 or \
        (config.get_float("observations", "leg_drift_stddev", default=0.0) or 0.0) > 0


def leg_covariance(leg_id, leg_time=None, jump_stddev=0.0, drift_stddev=0.0, drift_time_s=3600.0):
    """Sparse ``B Σ_ℓ Bᵀ`` over the receptors of one flight.

    ``Σ_ℓ[k, m] = jump_stddev² δ_km + drift_stddev² exp(−|t_k − t_m| / drift_time_s)``,
    with ``t_k`` the mean of ``leg_time`` over leg ``k``. Equivalent to solving one
    additive offset per leg jointly with the fluxes, with that prior.

    Parameters
    ----------
    leg_id:
        Per-receptor leg label (any hashable ints; one flight).
    leg_time:
        Per-receptor elapsed time (s). Needed only when ``drift_stddev > 0``.
    """
    import scipy.sparse as sp

    leg_id = np.asarray(leg_id)
    n = leg_id.size
    legs, inv = np.unique(leg_id, return_inverse=True)
    B = sp.csr_matrix((np.ones(n), (np.arange(n), inv)), shape=(n, legs.size))
    S = jump_stddev ** 2 * np.eye(legs.size)
    if drift_stddev > 0:
        if leg_time is None:
            raise ValueError("a time-correlated leg term needs per-receptor leg_time")
        t = np.asarray(leg_time, dtype=float)
        tm = np.array([t[inv == k].mean() for k in range(legs.size)])
        S = S + drift_stddev ** 2 * np.exp(-np.abs(tm[:, None] - tm[None, :]) / max(drift_time_s, 1e-9))
    return (B @ sp.csr_matrix(S) @ B.T).tocsr()


def receptors_to_km(lat, lon, lat0=None, lon0=None):
    """Project receptor lat/lon to a local east/north plane in km.

    An equirectangular projection about a reference point — accurate for the
    ~100 km spatial extent of a single flight and giving Euclidean distances in km
    suitable for the correlation builder.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    lat0 = float(np.mean(lat)) if lat0 is None else lat0
    lon0 = float(np.mean(lon)) if lon0 is None else lon0
    x = np.radians(lon - lon0) * np.cos(np.radians(lat0)) * _EARTH_RADIUS_KM
    y = np.radians(lat - lat0) * _EARTH_RADIUS_KM
    return np.column_stack([x, y])


def build_obs_error_covariance(
    lat, lon, config, measurement_variance=None, leg_id=None, leg_time=None,
):
    """Assemble ``R`` for the HALO observations from its error components.

    Reads the ``[observations]`` config section:

    * ``measurement_stddev`` — per-receptor measurement 1-sigma (used if
      ``measurement_variance`` is not supplied explicitly).
    * ``mdm_stddev`` — representation+transport 1-sigma.
    * ``mdm_correlation_length_km`` — along-track decorrelation length; ``0``
      makes the MDM diagonal (independent).
    * ``error_inflation`` — multiplies the whole ``R`` (>= 1).
    * ``leg_offset_stddev`` — 1-sigma of an independent offset per survey leg
      (default 0 = off). M6: 0.0132 ppm.
    * ``leg_drift_stddev``, ``leg_drift_time_min`` — 1-sigma and e-folding time of a
      leg offset correlated between legs in time (default 0 = off; τ default 60 min).
      Both leg terms need ``leg_id`` (and the drift also ``leg_time``).

    Parameters
    ----------
    lat, lon:
        Receptor coordinates.
    measurement_variance:
        Optional explicit per-receptor measurement variance (e.g. from the HALO
        product). Overrides ``measurement_stddev``.
    leg_id, leg_time:
        Per-receptor leg label and elapsed time (s) for this flight, as from
        :func:`halo_oe.background.receptor_legs`. Required when a leg term is set.

    Returns
    -------
    goe.Covariance
        ``R``; a :class:`goe.SparseCovariance` when an MDM correlation length is
        set, otherwise a :class:`goe.DiagonalCovariance`.
    """
    lat = np.asarray(lat, dtype=float)
    n = lat.shape[0]

    if measurement_variance is None:
        meas_sd = config.get_float("observations", "measurement_stddev", default=0.0)
        meas_var = np.full(n, meas_sd ** 2)
    else:
        meas_var = np.broadcast_to(np.asarray(measurement_variance, dtype=float), (n,)).astype(float)

    mdm_sd = config.get_float("observations", "mdm_stddev", default=0.0)
    corr_km = config.get_float("observations", "mdm_correlation_length_km", default=0.0)
    inflation = config.get_float("observations", "error_inflation", default=1.0)

    if mdm_sd > 0 and corr_km and corr_km > 0:
        coords = receptors_to_km(lat, lon)
        R = covariance_from_coordinates(
            coords, stddev=mdm_sd, correlation_length=corr_km,
            diagonal_variance=meas_var + mdm_sd ** 2,
        )
    else:
        # no correlation requested -> plain diagonal (measurement + uncorrelated MDM)
        R = DiagonalCovariance(meas_var + mdm_sd ** 2)

    if leg_terms_enabled(config):
        import scipy.sparse as sp
        from goe.covariance import SparseCovariance
        if leg_id is None:
            raise ValueError("[observations] leg_offset_stddev / leg_drift_stddev need per-receptor leg ids")
        L = leg_covariance(
            leg_id, leg_time,
            jump_stddev=config.get_float("observations", "leg_offset_stddev", default=0.0) or 0.0,
            drift_stddev=config.get_float("observations", "leg_drift_stddev", default=0.0) or 0.0,
            drift_time_s=60.0 * (config.get_float("observations", "leg_drift_time_min", default=60.0) or 60.0),
        )
        base = R.matrix if isinstance(R, SparseCovariance) else sp.diags(R.diagonal())
        R = SparseCovariance((base + L).tocsr())

    if inflation != 1.0:
        if isinstance(R, DiagonalCovariance):
            return DiagonalCovariance(inflation * R.diagonal())
        from goe.covariance import ScaledCovariance
        R = ScaledCovariance(R, inflation)
    return R
