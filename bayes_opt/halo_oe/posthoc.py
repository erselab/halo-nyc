"""Post-hoc re-solves from a saved bundle's factors, without the Jacobians.

A bundle written by :func:`halo_oe.io_bundle.save_inversion` from an
observation-space solve stores ``W = Sa Hᵀ`` (``n_state x n_obs``), the
Cholesky factor of ``G = H Sa Hᵀ + R`` and the prior mean ``xa``; ``fields.nc``
stores the innovation pieces (``enhancement``, ``prior_modeled``). That is
enough to re-solve *exactly*, in minutes, for anything that keeps the forward
operator H and the prior's structure:

* a different observation-error covariance R (``[observations]`` settings);
* a global prior-covariance scale ``alpha`` (``Sa -> alpha Sa``, every block);
* dropping observations (e.g. whole legs, ``[background] exclude_legs``).

Changing the prior correlation length, category grouping, inventory or
transport still needs a full run (they change H or Sa's structure).

Identities used (``d = z - H xa``, ``HSH = H Sa Hᵀ = G_old - R_old``)::

    G_new        = alpha HSH[k, k] + R_new[k, k]
    x̂ - xa       = alpha W[:, k] G_new⁻¹ d
    diag(Ŝ)      = alpha diag(Sa) - alpha² rowsum(W ∘ (G_new⁻¹ Wᵀ)ᵀ)
    z - H x̂      = R_new G_new⁻¹ d               (posterior residual)
    reduced χ²   = dᵀ G_new⁻¹ d / n,  DOFS = n - tr(R_new G_new⁻¹)

:func:`derive_bundle` writes a complete new bundle (``factors.npz``,
``fields.nc``, ``posterior.nc``, ``report.json``, ``layout.json``,
``config.ini``) in the same format as a real run, so ``run_halo.py
--plot-only`` and every bundle-reading tool work on it unchanged. Its
``config.ini`` holds the equivalent settings for a real run (``alpha`` applied
as ``sqrt(alpha)`` to ``[category_uncertainty]``, ``[offset] stddev`` and
``[buffer] stddev``/``stddev_floor``) plus a ``[derived]`` provenance section.

W is never loaded whole: it is streamed in row chunks (read via a memory map
into the uncompressed ``.npz``) and the derived ``W`` is streamed back out, so
peak memory is a few GB beyond the ``n_obs x n_obs`` matrices.
"""

from __future__ import annotations

import json
import os
import shutil
import zipfile

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from goe.config import Config

__all__ = ["npz_member", "read_bundle_factors", "bundle_R", "derive_bundle", "BundleView",
           "aggregation_matrix", "FactorSolver", "Solution", "CONV_GG_PER_YR", "DEFAULT_REGIONS"]


# --------------------------------------------------------------------- I/O
def npz_member(npz_path: str, name: str, mmap: bool = False):
    """Read one array from an ``.npz``; ``mmap=True`` memory-maps it (stored members only)."""
    with zipfile.ZipFile(npz_path) as z:
        if not mmap:
            with z.open(name) as fh:
                return np.load(fh)
        info = z.getinfo(name)
        if info.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f"{name} in {npz_path} is compressed; cannot memory-map")
        with z.open(name) as fh:
            version = np.lib.format.read_magic(fh)
            reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                      else np.lib.format.read_array_header_2_0)
            shape, fortran, dtype = reader(fh)
            header_len = fh.tell()
    with open(npz_path, "rb") as f:                 # local file header: name/extra lengths
        f.seek(info.header_offset + 26)
        n_name, n_extra = (int(v) for v in np.frombuffer(f.read(4), "<u2"))
    offset = info.header_offset + 30 + n_name + n_extra + header_len
    return np.memmap(npz_path, dtype=dtype, mode="r", shape=shape,
                     order="F" if fortran else "C", offset=offset)


def read_bundle_factors(bundle: str) -> dict:
    """Layout, factor arrays (W memory-mapped) and the G Cholesky factor of a bundle."""
    with open(os.path.join(bundle, "layout.json")) as f:
        layout = json.load(f)
    post = layout["posterior"]
    if post.get("strategy") != "observation":
        raise ValueError("post-hoc re-solve needs an observation-space bundle")
    path = os.path.join(bundle, "factors.npz")
    with zipfile.ZipFile(path) as z:
        names = [n[:-4] for n in z.namelist()]
    arrays = {n: npz_member(path, n + ".npy", mmap=(n == "W")) for n in names}
    # cho_factor leaves junk in the unused triangle: zero it before any L Lᵀ use
    L = arrays["G_chol"]
    L = np.tril(L) if post.get("G_lower", True) else np.triu(L).T
    return dict(layout=layout, arrays=arrays, L=L, path=path)


def bundle_R(lat, lon, flight, cfg, leg_id=None, leg_time=None) -> np.ndarray:
    """Dense block-diagonal R for these receptors, built exactly as the pipeline does.

    ``leg_id`` / ``leg_time`` (per receptor) are needed when ``[observations]`` sets a
    leg term (``leg_offset_stddev`` or ``leg_drift_stddev``); see :meth:`BundleView.legs`.
    """
    from .obs_error import build_obs_error_covariance

    lat, lon, flight = np.asarray(lat, float), np.asarray(lon, float), np.asarray(flight)
    R = np.zeros((lat.size, lat.size))
    for f in np.unique(flight):
        m = np.flatnonzero(flight == f)
        Rf = build_obs_error_covariance(lat[m], lon[m], cfg,
                                        leg_id=None if leg_id is None else np.asarray(leg_id)[m],
                                        leg_time=None if leg_time is None else np.asarray(leg_time)[m])
        R[np.ix_(m, m)] = (Rf.matrix.toarray() if hasattr(Rf, "matrix") else Rf.to_dense())
    return R


def _exclude_legs_mask(receptors, flight_ids, cfg, spec):
    """Receptor mask for a ``fid:leg, ...`` spec, using the pipeline's leg logic."""
    from .background import flag_excluded_legs

    class _J:  # the attributes flag_excluded_legs reads from a JacobianFile
        pass

    cfg.apply_overrides([f"background.exclude_legs={spec}"])
    fl = np.asarray(receptors["receptor_flight"]).astype(int)
    out = np.zeros(fl.size, bool)
    for i, fid in enumerate(flight_ids):
        m = fl == i
        j = _J()
        j.n_receptors = int(m.sum())
        j.receptor_lat = np.asarray(receptors["receptor_lat"])[m]
        j.receptor_lon = np.asarray(receptors["receptor_lon"])[m]
        out[m] = flag_excluded_legs(j, cfg, fid=fid)
    return out


def _scale_config(cfg: Config, alpha: float) -> None:
    """Express Sa -> alpha Sa as config settings (every block's σ x sqrt(alpha))."""
    s = float(np.sqrt(alpha))
    sec = cfg.section("category_uncertainty") or {"default": "0.5"}
    for k, v in sec.items():
        cfg.set("category_uncertainty", k, repr(float(v) * s))
    cfg.set("offset", "stddev", repr(cfg.get_float("offset", "stddev", default=0.05) * s))
    if cfg.section("buffer"):
        cfg.set("buffer", "stddev", repr(cfg.get_float("buffer", "stddev", default=1.0) * s))
        cfg.set("buffer", "stddev_floor",
                repr(cfg.get_float("buffer", "stddev_floor", default=0.0) * s))


def _write_npy_stream(zf, name, shape, dtype, chunks):
    """Write an .npy member to an open ZipFile from an iterator of C-order row chunks."""
    with zf.open(name, "w", force_zip64=True) as fh:
        np.lib.format.write_array_header_2_0(
            fh, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
                 "fortran_order": False, "shape": tuple(shape)})
        for c in chunks:
            fh.write(np.ascontiguousarray(c, dtype=dtype).tobytes())


# ------------------------------------------------------------- re-solve
def derive_bundle(src: str, dst: str, *, alpha: float = 1.0, overrides=None,
                  exclude_legs: str | None = None, row_chunk: int = 4000,
                  verbose: bool = True) -> dict:
    """Write a bundle re-solved from ``src``'s factors with a new R / Sa scale / data subset.

    Parameters
    ----------
    src, dst:
        Source bundle directory and the new bundle directory (created).
    alpha:
        Global prior-covariance scale (``Sa -> alpha Sa``, all blocks).
    overrides:
        ``section.key=value`` config overrides; only ``[observations]`` (R) and
        ``[background] exclude_legs`` are honoured -- anything that would change H
        or Sa's structure raises.
    exclude_legs:
        Optional ``fid:leg, ...`` legs to drop from the fit (in addition to any
        receptors ``src`` already excluded).

    Returns a dict of diagnostics (reduced χ², DOFS, report totals).
    """
    import netCDF4
    from adapters.gridded_state import Grid, GriddedState
    from .flux import cell_areas_m2

    say = print if verbose else (lambda *a, **k: None)
    overrides = list(overrides or [])
    for ov in overrides:
        sec = ov.split("=", 1)[0].rsplit(".", 1)[0].strip()
        if sec != "observations" and ov.split("=", 1)[0].strip() != "background.exclude_legs":
            raise ValueError(f"override {ov!r} changes H or Sa's structure; needs a full run")
    if exclude_legs is None:
        for ov in overrides:
            if ov.split("=", 1)[0].strip() == "background.exclude_legs":
                exclude_legs = ov.split("=", 1)[1]

    F = read_bundle_factors(src)
    layout, arrays, L_old = F["layout"], F["arrays"], F["L"]
    W = arrays["W"]
    n_state, n_old = W.shape
    blocks = layout["blocks"]
    cats = layout["gridded_blocks"]
    sa_struct = layout["posterior"]["Sa"]

    cfg_old = Config(os.path.join(src, "config.ini"))
    cfg_new = Config(os.path.join(src, "config.ini")).apply_overrides(
        [o for o in overrides if not o.startswith("background.exclude_legs")])

    with netCDF4.Dataset(os.path.join(src, "fields.nc")) as ds:
        rec = {v: np.asarray(ds[v][:]) for v in ds.variables
               if v.startswith("receptor") or v in ("enhancement", "modeled", "prior_modeled",
                                                    "outlier_flag")}
        grid = Grid(np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:]))
        active = np.asarray(ds["active"][:])
        groupprior = {c: np.asarray(ds[f"groupprior_{c}"][:]) for c in cats}
    n_rec = rec["receptor_lat"].size
    used_old = (rec.get("outlier_flag", np.zeros(n_rec)) == 0)
    if used_old.sum() != n_old:
        raise ValueError(f"{src}: {used_old.sum()} receptors in fit but W has {n_old} columns")

    drop = np.zeros(n_rec, bool)
    if exclude_legs:
        drop = _exclude_legs_mask(rec, layout["flight_ids"], Config(os.path.join(src, "config.ini")),
                                  exclude_legs)
        cfg_new.set("background", "exclude_legs", exclude_legs)
    used_new = used_old & ~drop
    k = used_new[used_old]                       # columns of W / rows of G kept
    n = int(k.sum())
    say(f"derive {src} -> {dst}: alpha={alpha}, overrides={overrides}, "
        f"n_obs {n_old} -> {n}")

    # --- observation-space pieces --------------------------------------
    # R is built per flight on *every* receptor in fields.nc and then subset, exactly
    # as the pipeline does (its local projection is centred on the receptors given)
    lat, lon, fl = rec["receptor_lat"], rec["receptor_lon"], rec["receptor_flight"]
    from .obs_error import leg_terms_enabled
    ids = t = None
    if leg_terms_enabled(cfg_old) or leg_terms_enabled(cfg_new):
        ids, t = BundleView(src).legs()
    R_old = bundle_R(lat, lon, fl, cfg_old, leg_id=ids, leg_time=t)[np.ix_(used_old, used_old)]
    HSH = L_old @ L_old.T - R_old
    del R_old
    R_new = bundle_R(lat, lon, fl, cfg_new, leg_id=ids, leg_time=t)[np.ix_(used_new, used_new)]
    G = alpha * HSH[np.ix_(k, k)] + R_new
    cf = cho_factor(G, lower=True)
    Lg = np.tril(cf[0])
    d_all = (rec["enhancement"] - rec["prior_modeled"])[used_old]
    d = d_all[k]
    Gd = cho_solve(cf, d)
    chi2 = float(d @ Gd) / n
    dofs = float(n - np.trace(cho_solve(cf, R_new)))
    # modeled enhancement H x̂ for every receptor the source had in its fit
    modeled_used = rec["prior_modeled"][used_old] + alpha * HSH[:, k] @ Gd
    del HSH

    # --- stream W: posterior mean, variance reduction, derived W --------
    xa = np.asarray(arrays["xa"], float)
    mean = np.empty(n_state)
    reduction = np.empty(n_state)
    os.makedirs(dst, exist_ok=True)
    out_npz = os.path.join(dst, "factors.npz")

    def w_chunks():
        for r0 in range(0, n_state, row_chunk):
            r1 = min(r0 + row_chunk, n_state)
            Wc = alpha * np.asarray(W[r0:r1])[:, k]               # chunk x n
            mean[r0:r1] = xa[r0:r1] + Wc @ Gd
            B = _tri_solve(Lg, Wc.T)                              # L⁻¹ Wᵀ, n x chunk
            reduction[r0:r1] = np.einsum("ij,ij->j", B, B)
            yield Wc

    sa_arrays = {}
    for name in arrays:
        if name.startswith("Sa."):
            a = np.asarray(arrays[name])
            if name.endswith(".var") or name.endswith(".data"):
                a = alpha * a
            sa_arrays[name] = a
    with zipfile.ZipFile(out_npz, "w", zipfile.ZIP_STORED, allowZip64=True) as zf:
        _write_npy_stream(zf, "W.npy", (n_state, n), "f8", w_chunks())
        for name, a in [("G_chol", cf[0]), ("xa", xa), ("mean", mean)] + list(sa_arrays.items()):
            with zf.open(name + ".npy", "w", force_zip64=True) as fh:
                np.lib.format.write_array(fh, np.asarray(a), allow_pickle=False)
    say(f"  wrote {out_npz}")

    # prior variance diagonal (alpha already applied in sa_arrays)
    sa_diag = []
    for i, blk in enumerate(sa_struct["blocks"]):
        if blk["type"] == "diagonal":
            sa_diag.append(sa_arrays[f"Sa.b{i}.var"])
        else:
            import scipy.sparse as sp
            S = sp.csr_matrix((sa_arrays[f"Sa.b{i}.data"], sa_arrays[f"Sa.b{i}.indices"],
                               sa_arrays[f"Sa.b{i}.indptr"]), shape=tuple(blk["shape"]))
            sa_diag.append(S.diagonal())
    post_var = np.concatenate(sa_diag) - reduction
    post_sd = np.sqrt(np.clip(post_var, 0, None))

    # --- flux report (same aggregation as halo_oe.flux.estimate_fluxes) --
    mask = np.zeros(grid.shape, bool); mask.reshape(-1)[active] = True
    core = GriddedState(grid, mask, name="core")
    areas = core.from_field(cell_areas_m2(grid))
    unit_scale = cfg_new.get_float("flux", "unit_scale", default=1.0)
    offs, s0 = {}, 0
    for b in blocks:
        offs[b["name"]] = (s0, b["size"]); s0 += b["size"]
    A = np.zeros((len(cats) + 1, n_state))
    for i, c in enumerate(cats):
        o, m_ = offs[c]
        A[i, o:o + m_] = groupprior[c] * areas * unit_scale
    A[-1] = A[:-1].sum(0)
    # Ŝ Aᵀ = alpha Sa Aᵀ - alpha² W G⁻¹ Wᵀ Aᵀ, via u = alpha Wᵀ a (one more W pass)
    U = np.zeros((n, A.shape[0]))
    rows = np.flatnonzero(np.abs(A).sum(0) > 0)
    for r0 in range(0, rows.size, row_chunk):
        rr = rows[r0:r0 + row_chunk]
        U += alpha * np.asarray(W[rr])[:, k].T @ A[:, rr].T
    SaA = np.zeros_like(A)
    for i, blk in enumerate(sa_struct["blocks"]):
        o, m_ = offs[blocks[i]["name"]]
        Ab = A[:, o:o + m_]
        if not Ab.any():
            continue
        if blk["type"] == "diagonal":
            SaA[:, o:o + m_] = Ab * sa_arrays[f"Sa.b{i}.var"]
        else:
            SaA[:, o:o + m_] = (_S_block(sa_arrays, i, blk) @ Ab.T).T
    cov = A @ SaA.T - U.T @ cho_solve(cf, U)
    prior_tot, post_tot = A @ xa, A @ mean
    report = dict(names=cats + ["total"], prior=prior_tot.tolist(), posterior=post_tot.tolist(),
                  posterior_stddev=np.sqrt(np.clip(np.diag(cov), 0, None)).tolist(),
                  scale_factor=(post_tot / np.where(prior_tot != 0, prior_tot, np.nan)).tolist(),
                  unit_label=cfg_new.get("flux", "unit_label", default="prior-units x m^2 (native)"))
    n_excl = int((~used_new).sum())
    report["diagnostics"] = {"reduced_chi_square": chi2, "n_obs_used": float(n),
                             "n_outliers": float(n_excl), "degrees_of_freedom": dofs}
    with open(os.path.join(dst, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # --- layout / config ------------------------------------------------
    layout_new = json.loads(json.dumps(layout))
    layout_new["derived"] = {"from": os.path.abspath(src), "alpha": alpha,
                             "overrides": overrides, "exclude_legs": exclude_legs}
    with open(os.path.join(dst, "layout.json"), "w") as f:
        json.dump(layout_new, f, indent=2)
    if alpha != 1.0:
        _scale_config(cfg_new, alpha)
    cfg_new.set("derived", "from", os.path.abspath(src))
    cfg_new.set("derived", "alpha", repr(alpha))
    cfg_new.set("derived", "note", "re-solved from saved factors by halo_oe.posthoc.derive_bundle; "
                "the settings above reproduce it in a real run")
    cfg_new.write(os.path.join(dst, "config.ini"))

    # --- fields.nc / posterior.nc: copy, then overwrite posterior-dependent vars
    parts = {b["name"]: slice(offs[b["name"]][0], offs[b["name"]][0] + b["size"]) for b in blocks}
    modeled = np.full(n_rec, np.nan); modeled[used_old] = modeled_used
    flag = (~used_new).astype("i1")
    shutil.copyfile(os.path.join(src, "fields.nc"), os.path.join(dst, "fields.nc"))
    with netCDF4.Dataset(os.path.join(dst, "fields.nc"), "a") as ds:
        ds["modeled"][:] = modeled
        if "outlier_flag" in ds.variables:
            ds["outlier_flag"][:] = flag
        else:
            ds.createVariable("outlier_flag", "i1", ("receptor",))[:] = flag
        for blk in ("bc", "buffer"):
            if blk in ds.variables and blk in parts:
                ds[blk][:] = mean[parts[blk]]
                ds[f"{blk}_stddev"][:] = post_sd[parts[blk]]
    if not os.path.exists(os.path.join(src, "posterior.nc")):
        say(f"  reduced χ² {chi2:.4f}, DOFS {dofs:.2f}; wrote {dst} (no posterior.nc in source)")
        return report
    shutil.copyfile(os.path.join(src, "posterior.nc"), os.path.join(dst, "posterior.nc"))
    with netCDF4.Dataset(os.path.join(dst, "posterior.nc"), "a") as ds:
        for c in cats:
            ds[c][:, :] = core.to_field(mean[parts[c]], fill=np.nan)
            ds[f"{c}_stddev"][:, :] = core.to_field(post_sd[parts[c]], fill=np.nan)
        for blk in ("bc", "buffer"):
            if blk in ds.variables and blk in parts:
                ds[blk][:] = mean[parts[blk]]
                ds[f"{blk}_stddev"][:] = post_sd[parts[blk]]
        if "outlier_flag" in ds.variables:
            ds["outlier_flag"][:] = flag
        for kk, v in report["diagnostics"].items():
            ds.setncattr(kk, float(v))
        for i, nm in enumerate(report["names"]):
            ds.setncattr(f"flux_prior_{nm}", report["prior"][i])
            ds.setncattr(f"flux_posterior_{nm}", report["posterior"][i])
            ds.setncattr(f"flux_posterior_stddev_{nm}", report["posterior_stddev"][i])
        ds.setncattr("derived_from", os.path.abspath(src))
        ds.setncattr("derived_alpha", float(alpha))
    say(f"  reduced χ² {chi2:.4f}, DOFS {dofs:.2f}; wrote {dst}")
    return report


def _S_block(sa_arrays, i, blk):
    import scipy.sparse as sp
    return sp.csr_matrix((sa_arrays[f"Sa.b{i}.data"], sa_arrays[f"Sa.b{i}.indices"],
                          sa_arrays[f"Sa.b{i}.indptr"]), shape=tuple(blk["shape"]))


def _tri_solve(L, B):
    from scipy.linalg import solve_triangular
    return solve_triangular(L, B, lower=True, check_finite=False)


# ======================================================================
# Light-weight bundle access and observation-space analysis
# ======================================================================
CONV_GG_PER_YR = 1e-6 * 16.04 * 3.15576e7 / 1e9   # µmol/s of CH4 -> Gg CH4 / yr
DEFAULT_REGIONS = {"core": None, "nyc_box": (40.4, 41.1, -74.3, -73.5)}


class BundleView:
    """Read a bundle's small files only (never ``factors.npz``).

    Exposes the report, config, grid/active cells, super-category prior
    densities (``group_prior``), per-receptor arrays (``receptors``), the
    per-category posterior scale on active cells (``scale``), and helpers for
    residuals, the in-fit mask, per-flight masks and per-receptor leg ids.
    """

    def __init__(self, path: str, name: str | None = None):
        import netCDF4
        from adapters.gridded_state import Grid
        from .flux import cell_areas_m2

        self.path = path
        self.name = name or os.path.basename(os.path.normpath(path))
        with open(os.path.join(path, "layout.json")) as f:
            self.layout = json.load(f)
        self.inventory = self.layout["inventory"]
        self.flight_ids = self.layout["flight_ids"]
        with open(os.path.join(path, "report.json")) as f:
            self.report = json.load(f)
        self.diagnostics = self.report.pop("diagnostics", {})
        self.cfg = Config(os.path.join(path, "config.ini"))
        with netCDF4.Dataset(os.path.join(path, "fields.nc")) as ds:
            self.grid = Grid(np.asarray(ds["lat"][:]), np.asarray(ds["lon"][:]))
            self.active = np.asarray(ds["active"][:])
            self.group_prior = {v[len("groupprior_"):]: np.ma.filled(ds[v][:], 0.0).astype(float)
                                for v in ds.variables if v.startswith("groupprior_")}
            self.receptors = {v: np.ma.filled(ds[v][:], np.nan) for v in ds.variables
                              if v.startswith("receptor") or v in
                              ("enhancement", "modeled", "prior_modeled", "outlier_flag")}
        self.categories = [c for c in self.report["names"] if c != "total"]
        glat, glon = np.meshgrid(self.grid.lat, self.grid.lon, indexing="ij")
        self.alat = glat.reshape(-1)[self.active]
        self.alon = glon.reshape(-1)[self.active]
        self.area = cell_areas_m2(self.grid).reshape(-1)[self.active]
        self.scale = {}
        pn = os.path.join(path, "posterior.nc")
        if os.path.exists(pn):
            with netCDF4.Dataset(pn) as ds:
                for c in self.categories:
                    if c in ds.variables:
                        self.scale[c] = np.ma.filled(ds[c][:], np.nan).reshape(-1)[self.active].astype(float)
        self._legs = None

    @property
    def resid(self):
        return self.receptors["enhancement"] - self.receptors["modeled"]

    @property
    def prior_resid(self):
        return self.receptors["enhancement"] - self.receptors["prior_modeled"]

    @property
    def good(self):
        """Receptors used in the fit (not flagged / excluded)."""
        flag = self.receptors.get("outlier_flag")
        flag = np.zeros(self.resid.size, bool) if flag is None else np.nan_to_num(flag).astype(bool)
        return ~flag & np.isfinite(self.resid)

    @property
    def flight(self):
        return self.receptors["receptor_flight"].astype(int)

    def flight_mask(self, fid):
        return self.flight == self.flight_ids.index(fid)

    def total_density(self):
        return sum(self.group_prior.values())

    def legs(self, flight_data_dir: str | None = None):
        """Per-receptor ``(leg_id, elapsed_seconds)``, using the pipeline's leg logic.

        Legs are segmented on *all* receptors of each flight (time-sorted), so ids
        match ``[background] exclude_legs`` and the §24 leg test on a full bundle.
        """
        if self._legs is None:
            from .background import _load_receptor_time, detect_legs
            fdd = flight_data_dir or self.cfg.get("background", "flight_data_dir")
            ids = np.full(self.flight.size, -1)
            t_all = np.full(self.flight.size, np.nan)
            for i, fid in enumerate(self.flight_ids):
                m = self.flight == i
                lat, lon = self.receptors["receptor_lat"][m], self.receptors["receptor_lon"][m]
                t = np.asarray(_load_receptor_time(fid, fdd, lat, lon), float)
                o = np.argsort(t, kind="stable")
                s = detect_legs(lat[o], lon[o], t[o],
                                gap_seconds=self.cfg.get_float("background", "leg_gap_seconds", default=8.0),
                                min_leg_size=self.cfg.get_int("background", "leg_min_size", default=10),
                                axis_deg=self.cfg.get_float("background", "leg_axis_deg", default=45.0))
                li = np.empty(m.sum(), int); li[o] = s
                ids[m] = li
                t_all[m] = t
            self._legs = (ids, t_all)
        return self._legs


def aggregation_matrix(view: BundleView, regions=None, unit_scale: float = CONV_GG_PER_YR):
    """``(names, A)``: one column per region x (category | total) over the state.

    ``A[:, j]`` is prior density x cell area x ``unit_scale`` on the region's cells
    of that category's block (state = multiplicative scale factors), so
    ``A.T @ x`` gives totals in Gg CH4/yr by default.
    """
    regions = DEFAULT_REGIONS if regions is None else regions
    blocks = view.layout["blocks"]
    cats = view.layout["gridded_blocks"]
    offs, s0 = {}, 0
    for b in blocks:
        offs[b["name"]] = (s0, b["size"]); s0 += b["size"]
    names, cols = [], []
    for reg, box in regions.items():
        inreg = np.ones(view.active.size, bool) if box is None else (
            (view.alat >= box[0]) & (view.alat <= box[1]) &
            (view.alon >= box[2]) & (view.alon <= box[3]))
        tot = np.zeros(s0)
        for c in cats:
            v = np.zeros(s0)
            o, n = offs[c]
            v[o:o + n] = np.where(inreg, view.group_prior[c] * view.area * unit_scale, 0.0)
            names.append(f"{reg}:{c}"); cols.append(v); tot += v
        names.append(f"{reg}:total"); cols.append(tot)
    return names, np.column_stack(cols)


def _sa_blocks(F):
    """Per-block (offset, size, kind, payload) of the bundle's prior covariance."""
    import scipy.sparse as sp
    out, s0 = [], 0
    for i, (b, cov) in enumerate(zip(F["layout"]["blocks"], F["layout"]["posterior"]["Sa"]["blocks"])):
        a = F["arrays"]
        if cov["type"] == "diagonal":
            out.append((s0, b["size"], "diag", np.asarray(a[f"Sa.b{i}.var"])))
        else:
            out.append((s0, b["size"], "sparse", sp.csr_matrix(
                (a[f"Sa.b{i}.data"], a[f"Sa.b{i}.indices"], a[f"Sa.b{i}.indptr"]),
                shape=tuple(cov["shape"]))))
        s0 += b["size"]
    return out


class Solution:
    """Result of :meth:`FactorSolver.solve` (all arrays over the kept receptors)."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class FactorSolver:
    """Exact observation-space re-solves from one bundle's saved factors.

    Holds ``HSH = H Sa Hᵀ`` and ``d = z - H xa`` over the receptors the bundle
    fitted, so any (``alpha``, ``R``, receptor subset) can be solved with one
    ``n_obs``-sized Cholesky; regional totals need one cached pass over ``W``.
    """

    def __init__(self, bundle: str):
        self.view = BundleView(bundle)
        self.F = read_bundle_factors(bundle)
        rec = self.view.receptors
        self.used = self.view.good                      # receptors in the source fit
        self.n = int(self.used.sum())
        if self.n != self.F["arrays"]["W"].shape[1]:
            raise ValueError("receptors in fit do not match W's columns")
        self.d = (rec["enhancement"] - rec["prior_modeled"])[self.used]
        R0 = self.R()
        L = self.F["L"]
        self.HSH = L @ L.T - R0
        self.R0 = R0

    # -- error covariances ------------------------------------------------
    def R(self, **settings) -> np.ndarray:
        """R over the fitted receptors for ``[observations]`` settings (default: the bundle's).

        Keyword names are ``[observations]`` keys, e.g. ``mdm_stddev=0.02`` or the M6 form
        ``measurement_stddev=0.0045, leg_offset_stddev=0.0132, mdm_stddev=0.0257,
        mdm_correlation_length_km=40``. Built on all receptors per flight then subset,
        as the pipeline does.
        """
        cfg = Config(os.path.join(self.view.path, "config.ini")).apply_overrides(
            [f"observations.{k}={v}" for k, v in settings.items()])
        rec = self.view.receptors
        from .obs_error import leg_terms_enabled
        ids = t = None
        if leg_terms_enabled(cfg):
            ids, t = self.view.legs()
        R = bundle_R(rec["receptor_lat"], rec["receptor_lon"], rec["receptor_flight"], cfg, leg_id=ids, leg_time=t)
        return R[np.ix_(self.used, self.used)]

    def mdm_correlation(self, corr_km: float) -> np.ndarray:
        """Unit-variance along-track MDM correlation (pipeline geometry) over fitted receptors."""
        from adapters.covariance_builders import covariance_from_coordinates
        from .obs_error import receptors_to_km
        rec = self.view.receptors
        lat, lon, fl = rec["receptor_lat"], rec["receptor_lon"], self.view.flight
        C = np.zeros((lat.size, lat.size))
        for f in np.unique(fl):
            m = np.flatnonzero(fl == f)
            S = covariance_from_coordinates(receptors_to_km(lat[m], lon[m]), stddev=1.0,
                                            correlation_length=corr_km,
                                            diagonal_variance=np.ones(m.size))
            C[np.ix_(m, m)] = S.matrix.toarray()
        return C[np.ix_(self.used, self.used)]

    # -- aggregates -------------------------------------------------------
    def aggregates(self, regions=None, unit_scale: float = CONV_GG_PER_YR, cache: bool = True,
                   row_chunk: int = 4000) -> dict:
        """``U = Wᵀ A``, prior variance/mean and saved posterior mean of each total.

        One pass over ``W``; cached in ``<bundle>/aggregates_cache.npz`` (keyed by
        regions and units, invalidated if ``factors.npz`` is newer).
        """
        names, A = aggregation_matrix(self.view, regions, unit_scale)
        key = json.dumps([regions if regions is not None else DEFAULT_REGIONS, unit_scale],
                         sort_keys=True, default=str)
        cpath = os.path.join(self.view.path, "aggregates_cache.npz")
        if cache and os.path.exists(cpath) and \
                os.path.getmtime(cpath) > os.path.getmtime(self.F["path"]):
            c = np.load(cpath, allow_pickle=False)
            if "key" in c and str(c["key"]) == key:
                return dict(names=names, A=A, U=c["U"], prior_var=c["pv"],
                            prior_mean=c["prior_mean"], post_mean=c["post_mean"])
        W = self.F["arrays"]["W"]
        nz = np.flatnonzero(np.abs(A).sum(1) > 0)
        U = np.zeros((self.n, A.shape[1]))
        for r0 in range(0, nz.size, row_chunk):
            rows = nz[r0:r0 + row_chunk]
            U += np.asarray(W[rows]).T @ A[rows]
        pv = np.zeros(A.shape[1])
        for o, n, kind, S in _sa_blocks(self.F):
            Ab = A[o:o + n]
            if not Ab.any():
                continue
            pv += ((Ab ** 2) * S[:, None]).sum(0) if kind == "diag" else np.einsum("ij,ij->j", Ab, S @ Ab)
        xa = np.asarray(self.F["arrays"]["xa"]); mean = np.asarray(self.F["arrays"]["mean"])
        out = dict(names=names, A=A, U=U, prior_var=pv, prior_mean=A.T @ xa, post_mean=A.T @ mean)
        if cache:
            np.savez(cpath, U=U, pv=pv, prior_mean=out["prior_mean"], post_mean=out["post_mean"],
                     key=np.array(key))
        return out

    # -- solve ------------------------------------------------------------
    def solve(self, alpha: float = 1.0, R: np.ndarray | None = None, keep=None,
              aggregates: dict | None = None, residuals: bool = False) -> Solution:
        """Re-solve with ``Sa -> alpha Sa``, a given R (default the bundle's) and a
        receptor subset ``keep`` (bool over fitted receptors; default all).

        Returns reduced χ², log marginal likelihood, DOFS, the posterior residual
        ``R G⁻¹ d`` and whitened innovations ``L⁻¹ d`` (if ``residuals``), and with
        ``aggregates`` the totals' posterior mean / sd and the gain ``K = G⁻¹ u``.
        """
        from scipy.linalg import solve_triangular
        k = np.ones(self.n, bool) if keep is None else np.asarray(keep, bool)
        R = self.R0 if R is None else R
        Rk = R[np.ix_(k, k)]
        G = alpha * self.HSH[np.ix_(k, k)] + Rk
        cf = cho_factor(G, lower=True, check_finite=False)
        d = self.d[k]
        Gd = cho_solve(cf, d, check_finite=False)
        q = float(d @ Gd)
        logdet = 2 * np.log(np.diag(cf[0])).sum()
        sol = Solution(keep=k, n=int(k.sum()), alpha=alpha, chi2=q / k.sum(),
                       loglik=-0.5 * (q + logdet + k.sum() * np.log(2 * np.pi)), cho=cf, Gd=Gd)
        if residuals:
            sol.residual = Rk @ Gd
            sol.whitened = solve_triangular(np.tril(cf[0]), d, lower=True, check_finite=False)
            sol.dofs = float(k.sum() - np.trace(cho_solve(cf, Rk, check_finite=False)))
        if aggregates is not None:
            Ua = alpha * aggregates["U"][k]
            K = cho_solve(cf, Ua, check_finite=False)
            sol.names = aggregates["names"]
            sol.K = K
            sol.mean = aggregates["prior_mean"] + Ua.T @ Gd
            sol.sd = np.sqrt(np.clip(alpha * aggregates["prior_var"] - np.einsum("ij,ij->j", Ua, K), 0, None))
        return sol

    def leg_influence(self, aggregates: dict, sol: Solution | None = None, alpha: float = 1.0,
                      R: np.ndarray | None = None) -> list[dict]:
        """Per leg: exact additive contribution ``Σ_leg K_i d_i`` to each total's
        posterior shift, and the change in each total when that leg is left out."""
        sol = sol or self.solve(alpha=alpha, R=R, aggregates=aggregates)
        ids, _ = self.view.legs()
        fl = self.view.flight
        k = sol.keep
        idk, flk = ids[self.used][k], fl[self.used][k]
        dk = self.d[k]
        R = self.R0 if R is None else R
        G = sol.alpha * self.HSH[np.ix_(k, k)] + R[np.ix_(k, k)]
        Ua = sol.alpha * aggregates["U"][k]
        rows = []
        for f, l in sorted({(int(a), int(b)) for a, b in zip(flk, idk)}):
            m = (flk == f) & (idk == l)
            keep = ~m
            loo = aggregates["prior_mean"] + Ua[keep].T @ cho_solve(
                cho_factor(G[np.ix_(keep, keep)], lower=True, check_finite=False), dk[keep],
                check_finite=False)
            rows.append(dict(flight=self.view.flight_ids[f], leg=l, n=int(m.sum()),
                             contrib=(sol.K[m] * dk[m, None]).sum(0), loo_change=loo - sol.mean))
        return rows

    def leg_mask(self, legs: dict) -> np.ndarray:
        """Bool over fitted receptors: True where (flight, leg) is in ``legs``
        (``{fid: [leg, ...]}``)."""
        ids, _ = self.view.legs()
        out = np.zeros(ids.size, bool)
        for fid, ls in legs.items():
            out |= self.view.flight_mask(fid) & np.isin(ids, ls)
        return out[self.used]
